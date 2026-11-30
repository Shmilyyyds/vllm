# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct FlexAttention metadata for request-aligned causal query groups."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _build_flex_paged_meta_kernel(
    starts,
    seq_lens,
    block_table,
    out_starts,
    out_lens,
    offsets,
    doc_ids,
    inverse,
    first_pages,
    num_tokens,
    bt_cols,
    bt_row_stride,
    bt_col_stride,
    start_stride,
    len_stride,
    num_blocks,
    page_stride,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    r = tl.program_id(0)
    r64 = r.to(tl.int64)
    begin = tl.load(starts + r64 * start_stride)
    end = tl.load(starts + (r64 + 1) * start_stride)
    length = tl.load(seq_lens + r64 * len_stride)
    tl.store(out_starts + r, begin)
    last = r == tl.num_programs(0) - 1
    if last:
        tl.store(out_starts + r + 1, end)
    tl.store(out_lens + r, length)
    tl.store(offsets + r, length - (end - begin))
    lanes = tl.arange(0, TILE)
    # FULL graphs can execute extra tokens beyond the last real request.
    doc_end = tl.minimum(tl.where(last, num_tokens, end), num_tokens)
    for i in range(tl.cdiv(doc_end - begin, TILE)):
        t = begin + i * TILE + lanes
        tl.store(doc_ids + t, tl.where(t < end, r, 0), t < doc_end)

    n = tl.minimum(tl.cdiv(tl.maximum(length, 0), BLOCK_SIZE), bt_cols)
    src = block_table + r64 * bt_row_stride
    inv = inverse + r64 * num_blocks
    pages = first_pages + r64 * page_stride
    for i in range(tl.cdiv(n, TILE)):
        j = i * TILE + lanes
        phys = tl.load(src + j.to(tl.int64) * bt_col_stride, j < n, 0)
        valid = (phys > 0) & (phys < num_blocks)
        # The inverse maps to the LAST occurrence, but the reference block
        # list emits the FIRST occurrence (even if the last is not yet causal).
        old = tl.atomic_max(inv + phys, j.to(tl.int64), mask=valid, sem="relaxed")
        first = valid & (old == -1)
        if tl.sum((valid & (old >= i * TILE)).to(tl.int32), 0) != 0:
            # Atomics on equal pages within this warp need not run in lane
            # order. Move the 'first' flag to the lowest lane for that page.
            same = phys[:, None] == phys[None, :]
            unseen = tl.max((same & first[None, :]).to(tl.int32), 1) != 0
            earliest = tl.min(tl.where(same, lanes[None, :], TILE), 1)
            first = valid & unseen & (lanes == earliest)
        tl.store(pages + j, tl.where(first, phys, 0), j < n)


@triton.jit
def _build_flex_block_mask_kernel(
    starts,
    seq_lens,
    offsets,
    doc_ids,
    first_pages,
    counts,
    indices,
    num_tokens,
    page_cols,
    page_stride,
    kv_stride,
    clear_end,
    BLOCK_SIZE: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    g = tl.program_id(0)
    begin = g * Q_BLOCK_SIZE
    r = tl.load(doc_ids + begin).to(tl.int64)
    end = tl.minimum(begin + Q_BLOCK_SIZE, num_tokens)
    last_q = end - 1 - tl.load(starts + r) + tl.load(offsets + r)
    length = tl.minimum(tl.load(seq_lens + r), last_q + 1)
    n = tl.minimum(tl.cdiv(tl.maximum(length, 0), BLOCK_SIZE), page_cols)
    src = first_pages + r * page_stride
    dst = indices + g.to(tl.int64) * kv_stride
    lanes = tl.arange(0, TILE)
    count = 0
    for i in range(tl.cdiv(n, TILE)):
        j = i * TILE + lanes
        page = tl.load(src + j, j < n, 0)
        keep = page != 0
        pos = count + tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(dst + pos, page, keep)
        count += tl.sum(keep.to(tl.int32), 0)
    tl.store(counts + g, count)
    # Clear old live columns and the one-past-the-end Flex prefetch sentinel.
    stop = tl.minimum(tl.maximum(count + 1, clear_end), kv_stride)
    for i in range(tl.cdiv(stop - count, TILE)):
        j = count + i * TILE + lanes
        tl.store(dst + j, -1, j < stop)


def stage_flex_paged_metadata(
    starts: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    out_starts: torch.Tensor,
    out_lens: torch.Tensor,
    offsets: torch.Tensor,
    doc_ids: torch.Tensor,
    inverse: torch.Tensor,
    first_pages: torch.Tensor,
    num_reqs: int,
    block_size: int,
) -> None:
    # Separate launch: all atomic scatters must see a cleared inverse.
    inverse[:num_reqs].fill_(-1)
    _build_flex_paged_meta_kernel[(num_reqs,)](
        starts,
        seq_lens,
        block_table,
        out_starts,
        out_lens,
        offsets,
        doc_ids,
        inverse,
        first_pages,
        doc_ids.numel(),
        first_pages.shape[1],
        block_table.stride(0),
        block_table.stride(1),
        starts.stride(0),
        seq_lens.stride(0),
        inverse.stride(0),
        first_pages.stride(0),
        BLOCK_SIZE=block_size,
        TILE=32,
        num_warps=1,
    )


def build_flex_block_list(
    starts: torch.Tensor,
    seq_lens: torch.Tensor,
    offsets: torch.Tensor,
    doc_ids: torch.Tensor,
    first_pages: torch.Tensor,
    counts: torch.Tensor,
    indices: torch.Tensor,
    clear_end: int,
    block_size: int,
    q_block_size: int,
) -> None:
    _build_flex_block_mask_kernel[(counts.numel(),)](
        starts,
        seq_lens,
        offsets,
        doc_ids,
        first_pages,
        counts,
        indices,
        doc_ids.numel(),
        first_pages.shape[1],
        first_pages.stride(0),
        indices.stride(0),
        clear_end,
        BLOCK_SIZE=block_size,
        Q_BLOCK_SIZE=q_block_size,
        TILE=128,
    )
