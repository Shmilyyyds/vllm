# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accepted-path KV movement for TreeSpark's FlexAttention target only."""

from collections.abc import Iterator

import torch

from vllm.profiler.benchmark import profiled


def _copy_rows(
    cache: torch.Tensor, slots: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
) -> None:
    # Flex layout: (blocks, heads, block size, KV width). Advanced indexing
    # snapshots *all* source rows before the write, even for overlapping paths.
    block_size = cache.shape[2]
    src_slots, dst_slots = slots[src], slots[dst]
    cache[dst_slots // block_size, :, dst_slots % block_size] = cache[
        src_slots // block_size, :, src_slots % block_size
    ]


def _unique_caches(
    caches: dict[str, torch.Tensor],
) -> Iterator[tuple[str, torch.Tensor]]:
    seen: set[int] = set()
    for name, cache in caches.items():
        ptr = cache.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            yield name, cache


@profiled("treespark.commit.kv_eager")
def commit_kv_eager(
    caches: dict[str, torch.Tensor],
    slot_mappings: dict[str, torch.Tensor],
    src: torch.Tensor,
    dst: torch.Tensor,
) -> None:
    for name, cache in _unique_caches(caches):
        _copy_rows(cache, slot_mappings[name], src, dst)


def _binding(t: torch.Tensor) -> tuple:
    # Freeze metadata, not values. Object identity alone misses set_/resize_.
    return t.data_ptr(), t.device, t.dtype, t.shape, t.stride()


class TreeKVCommitGraphs:
    """One graph per accepted length; only used on the serialized runner stream."""

    MAX_ROWS = 7

    @classmethod
    def capture(
        cls,
        caches: dict[str, torch.Tensor],
        max_rows: int,
        max_slots: int,
        stream: torch.cuda.Stream,
    ) -> "TreeKVCommitGraphs | None":
        n = min(max_rows, max_slots, cls.MAX_ROWS)
        if not caches or n < 1:
            return None
        device = next(iter(caches.values())).device
        if (
            device.type != "cuda"
            or stream.device != device
            or any(
                t.device != device
                or t.layout != torch.strided
                or t.ndim != 4
                or not t.numel()
                or t.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                for t in caches.values()
            )
        ):
            return None
        return cls(caches, n, max_slots, device, stream)

    def __init__(
        self,
        caches: dict[str, torch.Tensor],
        n: int,
        max_slots: int,
        device: torch.device,
        stream: torch.cuda.Stream,
    ) -> None:
        # Pin the captured storages, even if a layer rebinds its original tensor.
        self._caches = [t.detach() for _, t in _unique_caches(caches)]
        self._bindings = {name: _binding(t) for name, t in caches.items()}
        self._first_layer = next(iter(caches))
        self._replay_stream: torch.cuda.Stream | None = None
        self._src = torch.arange(n, device=device)
        self._dst = self._src.clone()
        self._slots = torch.arange(max_slots, device=device)
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._replays = 0

        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            # Warm ATen on a few *private* pages, never on real or dummy KV
            # (dummy slot mappings can contain PAD). Capture itself only records.
            layouts = {(t.shape[1:], t.dtype) for t in self._caches}
            for (heads, block_size, width), dtype in layouts:
                blocks = (n + block_size - 1) // block_size
                scratch = torch.zeros(
                    (blocks, block_size, heads, width), device=device, dtype=dtype
                ).transpose(1, 2)
                for size in range(1, n + 1):
                    _copy_rows(scratch, self._slots, self._src[:size], self._dst[:size])
            for size in range(1, n + 1):
                graph = torch.cuda.CUDAGraph()
                # Independent private pools: lengths may replay in any order.
                with torch.cuda.graph(graph, stream=stream):
                    for cache in self._caches:
                        _copy_rows(
                            cache, self._slots, self._src[:size], self._dst[:size]
                        )
                self._graphs[size] = graph
        # Startup may run on a different stream from serving. Complete warmup
        # here, then bind the fixed input buffers to the first serving stream.
        stream.synchronize()

    def try_replay(
        self,
        caches: dict[str, torch.Tensor],
        slot_mappings: dict[str, torch.Tensor],
        src: torch.Tensor,
        dst: torch.Tensor,
        row_bounds: tuple[int, int],
    ) -> bool:
        graph = self._graphs.get(src.numel())
        slots = slot_mappings.get(self._first_layer)
        if (
            graph is None
            or slots is None
            or slots.device != self._slots.device
            or slots.dtype != self._slots.dtype
            or slots.ndim != 1
            or not 0 <= row_bounds[0] <= row_bounds[1] < slots.numel()
            or slots.numel() > self._slots.numel()
            or src.device != slots.device
            or dst.device != slots.device
            or src.shape != dst.shape
            or src.ndim != 1
            or src.dtype != torch.long
            or dst.dtype != torch.long
            or len(caches) != len(self._bindings)
        ):
            return False
        # Same layer order also preserves first-alias-wins eager semantics.
        # One group shares *one* live slot tensor, possibly a new view each step.
        for (name, cache), (bound_name, signature) in zip(
            caches.items(), self._bindings.items(), strict=True
        ):
            if (
                name != bound_name
                or slot_mappings.get(name) is not slots
                or _binding(cache) != signature
            ):
                return False
        stream = torch.cuda.current_stream(slots.device)
        if self._replay_stream is None:
            self._replay_stream = stream
        elif self._replay_stream != stream:
            return False
        self._replay(graph, slots[: row_bounds[1] + 1], src, dst)
        self._replays += 1
        return True

    def stats(self) -> dict[str, list[int] | int]:
        return {"captured_rows": sorted(self._graphs), "replays": self._replays}

    @profiled("treespark.commit.kv_graph")
    def _replay(
        self,
        graph: torch.cuda.CUDAGraph,
        slots: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> None:
        # Device-to-device on the replay stream. No .item(), host staging race,
        # or device sync. Padded/stale rows outside this step are never indexed.
        self._slots[: slots.numel()].copy_(slots)
        self._src[: src.numel()].copy_(src)
        self._dst[: dst.numel()].copy_(dst)
        graph.replay()
