# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import torch

from vllm.profiler.benchmark import profiled
from vllm.triton_utils import HAS_TRITON, tl, triton

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch
    from vllm.v1.worker.utils import AttentionGroup


@triton.jit
def _stage_tree_attention_kernel(
    packed,
    base_positions,
    positions,
    visibility,
    offsets,
    num_reqs,
    num_actual,
    num_padded,
    WIDTH: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    POS_TILE: tl.constexpr,
):
    req, tile = tl.program_id(0), tl.program_id(1)
    stride: tl.constexpr = 4 + 2 * (WIDTH - 1)
    meta = packed + req * stride
    begin = tl.load(meta, req < num_reqs, num_padded)
    anchor = tl.load(meta + 1, req < num_reqs, -1)
    reserved = tl.load(meta + 2, req < num_reqs, 0)
    count = tl.load(meta + 3, req < num_reqs, 0)
    if tile == 0:
        tl.store(offsets + req, tl.where(reserved > 0, anchor - begin, -1))

    # One writer per query row; the last live request also owns graph padding.
    end = tl.load(meta + stride, req + 1 < num_reqs, num_padded)
    anchor_pos = tl.load(
        base_positions + anchor, (anchor >= 0) & (anchor < num_actual), 0
    )
    for off in range(begin + tile * POS_TILE, end, POS_TILE * tl.num_programs(1)):
        idx = off + tl.arange(0, POS_TILE)
        live = (idx < end) & (idx < num_actual)
        base = tl.load(base_positions + idx, live, 0)
        local = idx - anchor
        inside = live & (anchor >= 0) & (local > 0) & (local <= reserved)
        depth = tl.load(meta + 4 + WIDTH - 1 + local - 1, inside & (local <= count), 0)
        tl.store(positions + idx, tl.where(inside, anchor_pos + depth, base), idx < end)

    rows = tile * R + tl.arange(0, R)
    cols = tl.arange(0, C)
    visible = ((reserved > 0) & (rows[:, None] <= reserved)) & (cols[None, :] == 0)
    if count > 0:
        cur = tl.where(rows <= count, rows, 0)
        for _ in range(MAX_DEPTH):
            visible |= (cur[:, None] > 0) & (cur[:, None] == cols[None, :])
            cur = tl.load(meta + 4 + cur - 1, (cur > 0) & (cur <= count), 0)
    address = (req.to(tl.int64) * WIDTH + rows[:, None]) * WIDTH + cols[None, :]
    tl.store(
        visibility + address, visible, (rows[:, None] < WIDTH) & (cols[None, :] < WIDTH)
    )


class TreeAttentionBuffers:
    """Tree inputs whose device addresses survive capture and graph replay."""

    def __init__(
        self,
        max_num_reqs: int,
        max_nodes: int,
        device: torch.device,
        max_num_tokens: int,
    ) -> None:
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.visibility = torch.zeros(
            (max_num_reqs, max_nodes + 1, max_nodes + 1),
            dtype=torch.bool,
            device=device,
        )
        self.anchor_offsets = torch.full(
            (max_num_reqs,), -1, dtype=torch.int64, device=device
        )

        self._packed = None
        if self.positions.is_cuda and torch.version.cuda is not None and HAS_TRITON:
            shape = (max_num_reqs, 4 + 2 * max_nodes)
            self._packed = torch.empty(shape, dtype=torch.int32, device=device)
            self._host = torch.empty(
                shape, dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._copied = torch.cuda.Event()

    def reset(self) -> None:
        self.visibility.zero_()
        self.anchor_offsets.fill_(-1)

    def _stage_cuda(
        self, tree: "TreeSparkBatch", positions: torch.Tensor, num_actual: int
    ) -> None:
        assert self._packed is not None
        n = len(tree.req_meta)
        width = self.visibility.shape[1]
        # Never overwrite pinned memory before its asynchronous H2D completes.
        # Normally the intervening verify already consumed the previous step.
        host = (
            self._host
            if self._copied.query()
            else torch.empty_like(self._host, pin_memory=True)
        )
        packed = host.numpy()
        packed[:n, :4] = tree.req_meta
        for req, proposal in tree.trees.items():
            count = tree.req_meta[req][3]
            packed[req, 4 : 4 + count] = proposal.parents[:count]
            start = 4 + width - 1
            packed[req, start : start + count] = proposal.depths[:count]
        self._packed[:n].copy_(host[:n], non_blocking=True)
        if host is self._host:
            self._copied.record(torch.cuda.current_stream(self.positions.device))
        grid = (self.visibility.shape[0], triton.cdiv(width, 8))
        _stage_tree_attention_kernel[grid](
            self._packed,
            positions,
            self.positions,
            self.visibility,
            self.anchor_offsets,
            n,
            num_actual,
            positions.numel(),
            width,
            tree.max_depth,
            8,
            triton.next_power_of_2(width),
            128,
        )
        # Verification indexes only actual rows. The draft still uses linear
        # batch.positions, and the target graph owns the padded output view.
        tree.positions = self.positions[:num_actual]

    @profiled("treespark.stage_attention")
    def stage(
        self,
        tree: "TreeSparkBatch | None",
        positions: torch.Tensor,
        num_actual_tokens: int | None = None,
    ) -> None:
        num_tokens = positions.numel()
        if num_tokens > self.positions.numel():
            raise ValueError("TreeSpark positions exceed the captured buffer capacity")
        if num_actual_tokens is None:
            num_actual_tokens = num_tokens
        if not 0 <= num_actual_tokens <= num_tokens:
            raise ValueError("Invalid TreeSpark token count")
        if tree is not None:
            if tree.base_positions.shape != positions.shape:
                raise ValueError(
                    "TreeSpark positions must match the padded input shape"
                )
            n, width = len(tree.req_meta), tree.width
            if n > self.visibility.shape[0] or width > self.visibility.shape[1]:
                raise ValueError("TreeSpark inputs exceed the captured buffer capacity")
            if (
                self._packed is not None
                and positions.device == self.positions.device
                and positions.is_contiguous()
                and positions.ndim == 1
            ):
                self._stage_cuda(tree, positions, num_actual_tokens)
                return
        self.reset()
        source = positions if tree is None else tree.positions
        self.positions[:num_actual_tokens].copy_(source[:num_actual_tokens])
        self.positions[num_actual_tokens:num_tokens].zero_()
        if tree is not None:
            self.visibility[:n, :width, :width].copy_(tree.visibility)
            self.anchor_offsets[:n].copy_(tree.anchor_offsets)

    def prepare_capture(self, num_tokens: int) -> dict[str, torch.Tensor]:
        self.reset()
        return {"positions": self.positions[:num_tokens].zero_()}

    def bind(
        self,
        attn_groups: list[list["AttentionGroup"]],
        target_layer_names: set[str],
    ) -> None:
        from vllm.v1.attention.backends.flex_attention import (
            FlexAttentionMetadataBuilder,
        )

        for groups in attn_groups:
            for group in groups:
                if target_layer_names.isdisjoint(group.layer_names):
                    continue
                if not target_layer_names.issuperset(group.layer_names):
                    raise ValueError(
                        "TreeSpark target and draft metadata must be separate"
                    )
                for builder in group.metadata_builders:
                    if not isinstance(builder, FlexAttentionMetadataBuilder):
                        raise ValueError("TreeSpark requires FlexAttention metadata")
                    builder.tree_visibility = self.visibility
                    builder.tree_anchor_offsets = self.anchor_offsets
