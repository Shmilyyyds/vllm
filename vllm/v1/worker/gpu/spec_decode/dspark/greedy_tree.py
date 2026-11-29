# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-shape greedy TreeSpark proposal, shared by eager and FULL replay."""

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from vllm.v1.worker.gpu.spec_decode.dspark.tree import DraftTree, draft_logits_to_target

if TYPE_CHECKING:
    from vllm.config.speculative import TreeSparkConfig


def _log_cutoff(theta: float) -> float:
    return math.log(theta) if theta else -math.inf


class GreedyTreeExpansion:
    def __init__(
        self,
        config: "TreeSparkConfig",
        max_num_reqs: int,
        depth: int,
        target_vocab_size: int,
        draft_topk: int | None,
        device: torch.device,
    ):
        self.max_nodes = config.max_nodes
        self.target_vocab_size = target_vocab_size
        self.draft_topk = draft_topk
        self.a, self.b = config.calibration_a, config.calibration_b
        self.default_cutoff = _log_cutoff(config.theta)
        self.ladder = [(n, t, _log_cutoff(v)) for n, t, v in config.theta_ladder]
        self.chain_min_batch_size = config.chain_min_batch_size
        # No branch beyond either the node budget or the draft support can win.
        self.k = min(config.max_children, self.max_nodes, target_vocab_size)
        if draft_topk is not None:
            self.k = min(self.k, draft_topk)
        self.beam = min(config.beam_width, self.max_nodes)
        self.depth = min(depth, self.max_nodes)
        self.unpruned_chain = self.k == 1 and not config.theta and not self.ladder

        self.active = torch.ones(max_num_reqs, dtype=torch.bool, device=device)
        self.log_cutoff = torch.full(
            (max_num_reqs,), -math.inf, dtype=torch.float64, device=device
        )
        self.child_limit = torch.full(
            (max_num_reqs,), self.k, dtype=torch.int32, device=device
        )
        self.child_ranks = torch.arange(self.k, dtype=torch.int32, device=device)
        slot_depths = []
        width = 1
        for d in range(self.depth):
            slots = width * self.k
            slot_depths.extend([d + 1] * slots)
            width = min(self.beam, slots)
        self.slot_depths = torch.tensor(slot_depths, dtype=torch.int64, device=device)
        self.rows = torch.arange(
            1,
            min(len(slot_depths), self.max_nodes) + 1,
            dtype=torch.int64,
            device=device,
        )
        # All four graph outputs are views of one contiguous transfer. Padding
        # beyond the static number of slots is zero for the buffer's lifetime.
        self.packed = torch.zeros(
            (max_num_reqs, 1 + 3 * self.max_nodes), dtype=torch.int64, device=device
        )
        self.counts, self.tokens, self.parents, self.depths = self.packed.split(
            [1, self.max_nodes, self.max_nodes, self.max_nodes], dim=1
        )
        self.num_valid_reqs = 0  # Host state, never set by capture or warmup.

    def stage_policy(
        self,
        n: int,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        temperature: torch.Tensor,
        *,
        dummy_run: bool,
    ) -> None:
        """Stage the first matching ladder entry; graph padding is never live."""
        self.active[n:].zero_()
        active = self.active[:n]
        cutoff = self.log_cutoff[:n]
        limit = self.child_limit[:n]
        if dummy_run:
            active.fill_(True)
            cutoff.fill_(-math.inf)
            limit.fill_(self.k)
            return
        torch.gt(num_sampled[:n], 0, out=active)
        cutoff.fill_(self.default_cutoff)
        if not self.ladder and self.chain_min_batch_size is None:
            return
        load = active.sum()
        if self.ladder:
            # policy() compares the exact stored float to a Python (double) limit.
            temp = temperature[idx_mapping[:n]].double()
            for max_batch, max_temp, value in reversed(self.ladder):
                cutoff.masked_fill_((load <= max_batch) & (temp <= max_temp), value)
        if self.chain_min_batch_size is not None:
            chain = load >= self.chain_min_batch_size
            limit.fill_(self.k).masked_fill_(chain, 1)
            cutoff.masked_fill_(chain, -math.inf)

    def expand(
        self, model: torch.nn.Module, base: torch.Tensor, anchors: torch.Tensor
    ) -> None:
        """Write a complete batch in-place. All temporary shapes are capture-static."""
        n = base.shape[0]
        reduced = model.draft_id_to_target_id is not None
        if not reduced:
            base = draft_logits_to_target(base, self.target_vocab_size)
        candidates = None
        if self.draft_topk is not None:
            candidates = base[:, : self.depth].topk(min(self.draft_topk, base.size(-1)))

        frontier = anchors.clamp(0, self.target_vocab_size - 1).view(n, 1)
        scores = self.log_cutoff.new_zeros((n, 1)).masked_fill_(
            ~self.active[:n, None], -math.inf
        )
        parent_ids = self.rows.new_zeros((n, 1))  # Pool id 0 is the anchor.
        allowed = self.child_ranks < self.child_limit[:n, None, None]
        pool_scores, pool_tokens, pool_parents = [], [], []
        offset = 1
        for d in range(self.depth):
            width = frontier.size(1)
            embed = model.markov_embed(frontier.reshape(-1))
            if candidates is None:
                bias = model.markov_bias(embed).view(n, width, -1)
                logits = base[:, d, None] + bias[..., : base.size(-1)]
                if hasattr(model, "apply_output_logit_transform"):
                    logits = model.apply_output_logit_transform(logits)
            else:
                values, indices = (
                    x[:, d, None].expand(-1, width, -1).reshape(n * width, -1)
                    for x in candidates
                )
                # Keep the draft-vocabulary layout: topk on compacted candidates
                # can break ties differently from the heap even for a single chain.
                dense = base.new_full((n * width, base.size(-1)), -math.inf)
                logits = model.apply_markov_bias_gathered(embed, dense, values, indices)
                logits = logits.view(n, width, -1)
            if not self.unpruned_chain:
                logits = logits.float().log_softmax(dim=-1)
            q, ids = logits.topk(min(self.k, logits.size(-1)), dim=-1)
            if reduced:
                ids = model.map_draft_to_target(ids)
            if ids.size(-1) < self.k:
                pad = (0, self.k - ids.size(-1))
                q, ids = F.pad(q, pad, value=-math.inf), F.pad(ids, pad)

            if self.unpruned_chain:
                # A single unthresholded branch only needs its finite argmax.
                child_scores = scores.unsqueeze(-1).masked_fill(
                    ~q.isfinite(), -math.inf
                )
            else:
                q = q.double()
                logit = q - torch.log1p(-q.exp().clamp_max_(1.0 - 1e-9))
                edge = F.logsigmoid(self.a * logit + self.b)
                child_scores = scores.unsqueeze(-1) + edge
                keep = (
                    allowed
                    & q.isfinite()
                    & (child_scores >= self.log_cutoff[:n, None, None])
                )
                child_scores = child_scores.masked_fill_(~keep, -math.inf)
            flat = child_scores.view(n, -1)
            tokens = ids.view(n, -1).masked_fill(~flat.isfinite(), 0)
            pool_scores.append(flat)
            pool_tokens.append(tokens)
            if self.k != 1:
                pool_parents.append(
                    parent_ids.unsqueeze(-1).expand_as(ids).reshape(n, -1)
                )
            if d + 1 < self.depth:
                if self.k == 1:
                    scores, frontier = flat, tokens
                else:
                    best = flat.argsort(dim=1, descending=True, stable=True)[
                        :, : self.beam
                    ]
                    scores, frontier = flat.gather(1, best), tokens.gather(1, best)
                    parent_ids = best + offset
            offset += flat.size(1)

        scores = torch.cat(pool_scores, dim=1)
        tokens = torch.cat(pool_tokens, dim=1)
        size = self.rows.numel()
        if self.k == 1:
            valid = scores.isfinite()
            parents, depths = self.rows - 1, self.rows
        else:
            # Sort BEFORE truncating. A topk followed by a stable sort can drop
            # the parent at a tied cutoff. Slot order already breaks ties by depth.
            selected = scores.argsort(dim=1, descending=True, stable=True)[:, :size]
            valid = scores.gather(1, selected).isfinite()
            tokens = tokens.gather(1, selected)
            depths = self.slot_depths[selected]
            raw_parents = torch.cat(pool_parents, dim=1).gather(1, selected)
            pool_to_row = self.rows.new_zeros((n, scores.size(1) + 1))
            pool_to_row.scatter_(1, selected + 1, self.rows.expand(n, -1))
            parents = pool_to_row.gather(1, raw_parents)
        self.counts[:n, 0].copy_(valid.sum(1))
        self.tokens[:n, :size].copy_(tokens)
        self.parents[:n, :size].copy_(torch.where(valid, parents, 0))
        self.depths[:n, :size].copy_(torch.where(valid, depths, 0))

    def consume(self, n: int) -> tuple[torch.Tensor, list[DraftTree]]:
        valid, self.num_valid_reqs = self.num_valid_reqs, 0
        if not valid:
            return self.tokens[:n].zero_(), [DraftTree() for _ in range(n)]
        if valid != n:
            raise ValueError("TreeSpark proposals belong to a different batch")
        m = self.max_nodes
        trees = []
        for row in self.packed[:n].tolist():  # Only device-to-host copy in publish.
            count = row[0]
            trees.append(
                DraftTree(
                    row[1 : 1 + count],
                    row[1 + m : 1 + m + count],
                    row[1 + 2 * m : 1 + 2 * m + count],
                )
            )
        return self.tokens[:n], trees
