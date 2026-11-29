# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accepted-path KV movement for TreeSpark's FlexAttention target only."""

from collections.abc import Iterator
from functools import lru_cache

import torch

from vllm.profiler.benchmark import profiled
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import async_tensor_h2d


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


_MAX_MOVES = 16
_TILE_WIDTH = 128


@triton.jit
def _snapshot_tile(base, src_offsets, dst_offsets, cols, col_stride, mask):
    offsets = cols[None, :] * col_stride
    data = tl.load(base + src_offsets[:, None] + offsets, mask=mask, other=0)
    # Different warps can own the source and destination of a swap. No store
    # may issue before *all* the reads of this disjoint head/column tile.
    tl.debug_barrier()
    tl.store(base + dst_offsets[:, None] + offsets, data, mask=mask)


@triton.jit
def _copy_kv_rows_fused_kernel(
    ptrs,
    slots,
    src,
    dst,
    n,
    num_slots,
    capacity: tl.constexpr,
    block_size: tl.constexpr,
    width: tl.constexpr,
    sb: tl.constexpr,
    sh: tl.constexpr,
    sp: tl.constexpr,
    sc: tl.constexpr,
    ELEMENT: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
):
    base = tl.load(ptrs + tl.program_id(0)).to(tl.pointer_type(ELEMENT))
    head = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2).to(tl.int64) * D + tl.arange(0, D)
    rows = tl.arange(0, M)
    s = tl.load(src + rows, rows < n, 0)
    d = tl.load(dst + rows, rows < n, 0)
    # Advanced indexing (the reference path) accepts negative indices.
    s = tl.where(s < 0, s + num_slots, s)
    d = tl.where(d < 0, d + num_slots, d)
    valid = (s >= 0) & (s < num_slots) & (d >= 0) & (d < num_slots)
    tl.device_assert((rows >= n) | valid, "TreeSpark row outside slot mapping")
    s = tl.load(slots + s, (rows < n) & valid, 0).to(tl.int64)
    d = tl.load(slots + d, (rows < n) & valid, 0).to(tl.int64)
    s = tl.where(s < 0, s + capacity, s)
    d = tl.where(d < 0, d + capacity, d)
    valid = valid & (s >= 0) & (s < capacity) & (d >= 0) & (d < capacity)
    tl.device_assert((rows >= n) | valid, "TreeSpark slot outside KV cache")
    s = s // block_size * sb + s % block_size * sp
    d = d // block_size * sb + d % block_size * sp
    mask = ((rows < n) & valid)[:, None] & (cols[None, :] < width)
    _snapshot_tile(base + head * sh, s, d, cols, sc, mask)


@triton.jit
def _copy_2d_rows_fused_kernel(
    ptrs,
    src,
    dst,
    n,
    num_rows,
    width: tl.constexpr,
    sr: tl.constexpr,
    sc: tl.constexpr,
    ELEMENT: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
):
    base = tl.load(ptrs + tl.program_id(0)).to(tl.pointer_type(ELEMENT))
    cols = tl.program_id(1).to(tl.int64) * D + tl.arange(0, D)
    rows = tl.arange(0, M)
    s = tl.load(src + rows, rows < n, 0).to(tl.int64)
    d = tl.load(dst + rows, rows < n, 0).to(tl.int64)
    valid = (s >= 0) & (s < num_rows) & (d >= 0) & (d < num_rows)
    tl.device_assert((rows >= n) | valid, "TreeSpark row outside hidden states")
    mask = ((rows < n) & valid)[:, None] & (cols[None, :] < width)
    _snapshot_tile(base, s * sr, d * sr, cols, sc, mask)


@lru_cache(maxsize=32)
def _pointer_table(device, stream, addresses, shape, strides, element_size):
    # Keep only the small address table, not the model storages. Keying by
    # stream makes both the first upload and eviction safe for queued kernels.
    span = 1
    for stride, size in sorted(zip(strides, shape)):
        if size > 1:
            if stride < span:
                return None  # internally overlapping/unsupported view
            span += (size - 1) * stride
    ordered = sorted(addresses)
    if any(b - a < span * element_size for a, b in zip(ordered, ordered[1:])):
        return None  # distinct pointers can still refer to overlapping views
    return async_tensor_h2d(list(addresses), device=device, dtype=torch.int64)


def _row_table(layers: list[torch.Tensor], ndim: int, device: torch.device):
    first = layers[0]
    if (
        first.ndim != ndim
        or first.layout != torch.strided
        or not first.numel()
        or first.device != device
        or first.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    shape, strides = first.shape, first.stride()
    if any(
        t.device != device
        or t.layout != torch.strided
        or t.dtype != first.dtype
        or t.shape != shape
        or t.stride() != strides
        for t in layers[1:]
    ):
        return None
    return _pointer_table(
        device,
        torch.cuda.current_stream(device).cuda_stream,
        tuple(t.data_ptr() for t in layers),
        shape,
        strides,
        first.element_size(),
    )


def _can_fuse(src: torch.Tensor, dst: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and torch.version.cuda is not None
        and src.is_cuda
        and 0 < src.numel() <= _MAX_MOVES
        and src.ndim == 1
        and src.shape == dst.shape
        and src.device == dst.device
        and src.dtype == dst.dtype == torch.long
        and src.is_contiguous()
        and dst.is_contiguous()
    )


def _launch_kv_copy(ptrs, cache, slots, src, dst, *, warmup=False):
    blocks, heads, block_size, width = cache.shape
    grid = (ptrs.numel(), heads, triton.cdiv(width, _TILE_WIDTH))
    args = (
        ptrs,
        slots,
        src,
        dst,
        src.numel(),
        slots.numel(),
        blocks * block_size,
        block_size,
        width,
        *cache.stride(),
        tl.uint32 if cache.element_size() == 4 else tl.uint16,
        _MAX_MOVES,
        _TILE_WIDTH,
    )
    if warmup:
        _copy_kv_rows_fused_kernel.warmup(*args, grid=grid)
    else:
        _copy_kv_rows_fused_kernel[grid](*args)


def commit_hidden_rows(
    hidden_states: list[torch.Tensor], src: torch.Tensor, dst: torch.Tensor
) -> None:
    if _can_fuse(src, dst):
        first = hidden_states[0]
        ptrs = _row_table(hidden_states, 2, src.device)
        if ptrs is not None:
            width = first.shape[1]
            _copy_2d_rows_fused_kernel[(ptrs.numel(), triton.cdiv(width, _TILE_WIDTH))](
                ptrs,
                src,
                dst,
                src.numel(),
                first.shape[0],
                width,
                *first.stride(),
                tl.uint32 if first.element_size() == 4 else tl.uint16,
                _MAX_MOVES,
                _TILE_WIDTH,
            )
            return
    for hidden in hidden_states:
        hidden.index_copy_(0, dst, hidden.index_select(0, src))


def _commit_kv_torch(caches, slot_mappings, src, dst) -> None:
    for name, cache in _unique_caches(caches):
        _copy_rows(cache, slot_mappings[name], src, dst)


@profiled("treespark.commit.kv_eager")
def commit_kv_eager(
    caches: dict[str, torch.Tensor],
    slot_mappings: dict[str, torch.Tensor],
    src: torch.Tensor,
    dst: torch.Tensor,
) -> None:
    if caches and _can_fuse(src, dst):
        # Match the reference: aliases after the first pointer are ignored,
        # so they need not have a slot mapping of their own.
        unique = list(_unique_caches(caches))
        slots = slot_mappings[unique[0][0]]
        if (
            slots.device == src.device
            and slots.dtype in (torch.int32, torch.int64)
            and slots.ndim == 1
            and slots.is_contiguous()
            and all(slot_mappings[name] is slots for name, _ in unique)
        ):
            layers = [t for _, t in unique]
            ptrs = _row_table(layers, 4, src.device)
            if ptrs is not None:
                _launch_kv_copy(ptrs, layers[0], slots, src, dst)
                return
    _commit_kv_torch(caches, slot_mappings, src, dst)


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
            # Compile without executing on live KV. Hold the pointer table for
            # the lifetime of the captured graphs, independent of LRU eviction.
            self._ptrs = (
                _row_table(self._caches, 4, device)
                if _can_fuse(self._src, self._dst)
                else None
            )
            if self._ptrs is None:
                layouts = {(t.shape[1:], t.dtype) for t in self._caches}
                for (heads, block_size, width), dtype in layouts:
                    blocks = (n + block_size - 1) // block_size
                    scratch = torch.zeros(
                        (blocks, block_size, heads, width), device=device, dtype=dtype
                    ).transpose(1, 2)
                    for size in range(1, n + 1):
                        _copy_rows(
                            scratch, self._slots, self._src[:size], self._dst[:size]
                        )
            for size in range(1, n + 1):
                src, dst = self._src[:size], self._dst[:size]
                if self._ptrs is not None:
                    _launch_kv_copy(
                        self._ptrs, self._caches[0], self._slots, src, dst, warmup=True
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    if self._ptrs is not None:
                        _launch_kv_copy(
                            self._ptrs, self._caches[0], self._slots, src, dst
                        )
                    else:
                        for cache in self._caches:
                            _copy_rows(cache, self._slots, src, dst)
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
