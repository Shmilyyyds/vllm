# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.profiler.benchmark import commit_path_range, profiled
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.dspark.greedy_tree import GreedyTreeExpansion
from vllm.v1.worker.gpu.spec_decode.dspark.kv_commit import (
    TreeKVCommitGraphs,
    commit_hidden_rows,
    commit_kv_eager,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.tree import (
    DraftTree,
    draft_logits_to_target,
    expand_tree,
    verify_tree,
)


def _generator(
    device: torch.device, seed: int, position: int, *, drafting: bool
) -> torch.Generator:
    # Use separate streams for proposals and verification for each position.
    key = (seed + (2 * position + drafting) * 0x9E3779B97F4A7C15) % (1 << 64)
    return torch.Generator(device=device).manual_seed(key)


class TreeSparkDraftLogits:
    """Fixed-address graph output, with validity managed outside graph replay."""

    def __init__(self, max_num_reqs: int):
        self.max_num_reqs = max_num_reqs
        self.values: torch.Tensor | None = None
        self.num_valid_reqs = 0

    def store(self, logits: torch.Tensor) -> None:
        if logits.ndim != 3 or logits.shape[0] > self.max_num_reqs:
            raise ValueError("TreeSpark draft logits exceed the request capacity")
        if self.values is None:
            if logits.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "TreeSpark draft logits must be warmed up before capture"
                )
            self.values = logits.new_empty((self.max_num_reqs, *logits.shape[1:]))
        elif (
            self.values.shape[1:] != logits.shape[1:]
            or self.values.dtype != logits.dtype
            or self.values.device != logits.device
        ):
            raise ValueError("TreeSpark draft logits changed their layout")
        self.values[: logits.shape[0]].copy_(logits)

    def reset(self) -> None:
        self.num_valid_reqs = 0

    def mark_valid(self, num_reqs: int) -> None:
        if self.values is None or not 0 < num_reqs <= self.max_num_reqs:
            raise ValueError("TreeSpark draft logits have no output for this batch")
        self.num_valid_reqs = num_reqs

    def consume(self, num_reqs: int) -> torch.Tensor | None:
        num_valid_reqs, self.num_valid_reqs = self.num_valid_reqs, 0
        if num_valid_reqs == 0:
            return None
        if num_valid_reqs != num_reqs:
            raise ValueError("TreeSpark draft logits belong to a different batch")
        assert self.values is not None
        return self.values[:num_reqs]


@dataclass
class TreeSparkBatch:
    trees: dict[int, DraftTree]
    # Per request: (first query row, absolute anchor or -1, reserved, valid).
    req_meta: list[tuple[int, int, int, int]]
    base_positions: torch.Tensor
    cu_logits: list[int]
    num_logits: int
    max_depth: int
    width: int
    accepted_src: list[int] = field(default_factory=list)
    accepted_dst: list[int] = field(default_factory=list)
    last_valid_ctx_end: int | None = None

    def active_context_tokens(self, num_tokens: int) -> int:
        """Length of the committed prefix, including holes in earlier requests."""
        if self.last_valid_ctx_end is None:
            return num_tokens
        return min(self.last_valid_ctx_end, num_tokens)

    @cached_property
    def valid_node_counts(self) -> dict[int, int]:
        return {
            i: count
            for i, (_, _, reserved, count) in enumerate(self.req_meta)
            if reserved
        }

    # The runner stages attention directly into its graph buffers. These views
    # are materialized only by callers without those buffers (e.g. CPU).
    @cached_property
    def anchor_offsets(self) -> torch.Tensor:
        offsets = [
            anchor - begin if reserved else -1
            for begin, anchor, reserved, _ in self.req_meta
        ]
        return torch.tensor(offsets, device=self.base_positions.device)

    @cached_property
    def visibility(self) -> torch.Tensor:
        masks = np.zeros((len(self.req_meta), self.width, self.width), dtype=bool)
        for i, (_, _, reserved, count) in enumerate(self.req_meta):
            if reserved:
                masks[i, : reserved + 1, 0] = True
            if count:
                masks[i, : count + 1, : count + 1] = self.trees[i].attention_mask(count)
        return torch.from_numpy(masks).to(self.base_positions.device)

    @cached_property
    def positions(self) -> torch.Tensor:
        result = self.base_positions.clone()
        for i, (_, anchor, reserved, count) in enumerate(self.req_meta):
            if reserved:
                result[anchor + 1 : anchor + reserved + 1] = self.base_positions[anchor]
            if count:
                result[anchor + 1 : anchor + count + 1] += result.new_tensor(
                    self.trees[i].depths[:count]
                )
        return result

    @cached_property
    def logit_depths(self) -> torch.Tensor:
        depths = np.zeros(self.num_logits, dtype=np.int32)
        for req, tree in self.trees.items():
            count = self.valid_node_counts[req]
            start = self.cu_logits[req] + 1
            depths[start : start + count] = tree.depths[:count]
        return async_tensor_h2d(depths, device=self.base_positions.device)

    @cached_property
    def draft_path_rows(self) -> torch.Tensor:
        paths = np.zeros((self.num_logits, self.max_depth), dtype=np.int64)
        for req, tree in self.trees.items():
            start = self.cu_logits[req]
            for j in range(self.valid_node_counts[req]):
                row = start + j + 1
                paths[row] = paths[start + tree.parents[j]]
                paths[row, tree.depths[j] - 1] = row
        return async_tensor_h2d(paths, device=self.base_positions.device)

    @classmethod
    def prepare(
        cls,
        batch: InputBatch,
        proposals: dict[str, DraftTree],
        scheduled: dict[str, list[int]],
        max_depth: int,
        *,
        async_scheduling: bool,
    ) -> "TreeSparkBatch | None":
        reserved_counts = [len(scheduled.get(req, ())) for req in batch.req_ids]
        width = max(reserved_counts, default=0) + 1
        if width == 1:
            return None
        trees = {}
        req_meta = []
        begins = batch.query_start_loc_np[: batch.num_reqs + 1].tolist()
        cu_logits = batch.cu_num_logits_np[: batch.num_reqs + 1].tolist()
        num_logits = len(batch.logits_indices)
        for i, (req_id, reserved) in enumerate(
            zip(batch.req_ids, reserved_counts, strict=True)
        ):
            begin, end = begins[i : i + 2]
            if not reserved:
                req_meta.append((begin, -1, 0, 0))
                continue
            tokens = scheduled[req_id]
            tree = proposals.get(req_id)
            placeholders = async_scheduling and all(token == -1 for token in tokens)
            if not placeholders and (tree is None or tokens != tree.tokens[:reserved]):
                raise RuntimeError(
                    "Scheduled TreeSpark nodes do not match the proposal"
                )
            count = min(reserved, len(tree.tokens)) if tree is not None else 0
            anchor = end - reserved - 1
            if not 0 <= begin <= anchor < end <= batch.num_tokens:
                raise RuntimeError("TreeSpark reserved nodes have no anchor row")
            start, logit_end = cu_logits[i : i + 2]
            if (
                not 0 <= start < logit_end <= num_logits
                or logit_end - start != reserved + 1
            ):
                raise RuntimeError("TreeSpark logits do not match reserved nodes")
            if count:
                assert tree is not None
                trees[i] = tree
            req_meta.append((begin, anchor, reserved, count))
        return cls(
            trees, req_meta, batch.positions, cu_logits, num_logits, max_depth, width
        )

    @profiled("treespark.verify_batch")
    def verify(
        self,
        logits: torch.Tensor,
        batch: InputBatch,
        sampler: Sampler,
        max_depth: int,
    ) -> SamplerOutput:
        states = sampler.sampling_states
        processed = logits
        if sampler.needs_logits_processing[batch.idx_mapping_np].any():
            processed = sampler.apply_sampling_params(
                logits,
                batch.expanded_idx_mapping,
                batch.idx_mapping,
                batch.idx_mapping_np,
                self.positions[batch.logits_indices],
                batch.input_ids[batch.logits_indices],
                self.logit_depths,
                batch.seq_lens_cpu_upper_bound.numpy(),
                draft_path_rows=self.draft_path_rows,
            )
        temps = states.temperature.np[batch.idx_mapping_np].tolist()
        ordinary = [r for r in range(batch.num_reqs) if r not in self.trees]
        root_samples = {}
        if ordinary:
            reqs = async_tensor_h2d(ordinary, device=logits.device, dtype=torch.long)
            roots = batch.cu_num_logits[reqs].long()
            # Gumbel noise is keyed by the original request slot and position,
            # not the row in this compact batch.
            pred = gumbel_sample(
                processed[roots],
                batch.idx_mapping[reqs],
                states.temperature.gpu,
                states.seeds.gpu,
                self.positions[batch.logits_indices[roots]],
                apply_temperature=False,
                is_drafting=False,
                use_fp64=sampler.use_fp64_gumbel,
            )
            root_samples = dict(zip(ordinary, pred.tolist(), strict=True))

        def read_roots(values: torch.Tensor, reqs: list[int]) -> dict[int, int]:
            roots = async_tensor_h2d(
                [self.cu_logits[r] for r in reqs],
                device=values.device,
                dtype=torch.long,
            )
            return dict(
                zip(reqs, values[batch.logits_indices[roots]].tolist(), strict=True)
            )

        stochastic = [r for r in self.trees if temps[r] > 0]
        probabilistic = [
            r
            for r in stochastic
            if self.trees[r].draft_sample_method == "probabilistic"
        ]
        root_positions = read_roots(self.positions, stochastic) if stochastic else {}
        anchors = read_roots(batch.input_ids, probabilistic) if probabilistic else {}
        greedy = (
            processed.argmax(dim=-1).tolist()
            if len(stochastic) < len(self.trees)
            else None
        )
        sampled = []
        lengths = []
        dims = sampler.get_logprobs_dims(batch.idx_mapping_np)
        need_selected = dims is not None or sampler.return_sampling_mask
        selected_rows = []
        selected_ids = []
        selected_row_offsets = [0]
        for req, slot in enumerate(batch.idx_mapping_np):
            start = self.cu_logits[req]
            tree = self.trees.get(req)
            path: list[int] = []
            if tree is None:
                tokens = [root_samples[req]]
            else:
                _, anchor_row, _, count = self.req_meta[req]
                stop = start + count + 1
                path, tokens = verify_tree(
                    tree,
                    count,
                    anchors.get(req, 0),
                    processed[start:stop],
                    temps[req],
                    _generator(
                        logits.device,
                        int(states.seeds.np[slot]),
                        root_positions[req],
                        drafting=False,
                    )
                    if temps[req]
                    else None,
                    greedy_tokens=greedy[start:stop]
                    if not temps[req] and greedy is not None
                    else None,
                )
                self.accepted_src.extend(anchor_row + node for node in path)
                self.accepted_dst.extend(
                    range(anchor_row + 1, anchor_row + 1 + len(path))
                )
            if req == batch.num_reqs - 1 and not batch.is_prefilling_np[req]:
                _, anchor, reserved, _ = self.req_meta[req]
                if reserved:
                    # commit packs accepted rows after the anchor. Only the
                    # last request's rejected suffix can be dropped globally.
                    self.last_valid_ctx_end = anchor + 1 + len(path)
            lengths.append(len(tokens))
            sampled.append(tokens + [-1] * (max_depth + 1 - len(tokens)))
            if need_selected:
                selected_rows.append(start)
                selected_rows.extend(start + row for row in path)
                if dims is not None:
                    selected_ids.extend(tokens)
                selected_row_offsets.append(len(selected_rows))

        sampled_tensor = async_tensor_h2d(
            sampled, device=logits.device, dtype=torch.long
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            async_tensor_h2d(lengths, dtype=torch.int32, device=logits.device),
            batch.seq_lens,
            batch.cu_num_logits,
            batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        logprobs = None
        rows = None
        if need_selected:
            rows = torch.tensor(selected_rows, dtype=torch.int64, device=logits.device)
        if dims is not None:
            num_logprobs, max_per_req_ids = dims
            assert rows is not None
            source = (
                processed
                if sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES
                else logits
            )
            logprobs = compute_topk_scores(
                source[rows],
                num_logprobs,
                torch.tensor(selected_ids, device=logits.device),
                selected_row_offsets,
                logprob_token_ids_state=sampler.logprob_token_ids_state,
                expanded_idx_mapping=batch.expanded_idx_mapping[rows],
                max_per_req_token_ids=max_per_req_ids,
                logits_mode=sampler.logprobs_mode in ("raw_logits", "processed_logits"),
            )
        sampling_mask = None
        if sampler.return_sampling_mask:
            assert rows is not None
            sampling_mask = SamplingMaskTensors.from_logits(
                processed,
                torch.tensor(
                    selected_row_offsets, dtype=torch.int32, device=logits.device
                ),
                num_sampled,
                max_num_kept=int(states.top_k.np[batch.idx_mapping_np].max()),
                rows_per_request=max_depth + 1,
                source_logit_rows=rows,
            )
        num_nans = None
        if sampler.compute_nans:
            cumulative_nans = get_num_nans(logits).cumsum(dim=0)
            cumulative_nans = torch.cat((cumulative_nans.new_zeros(1), cumulative_nans))
            num_nans = cumulative_nans[batch.cu_num_logits.long()].diff()
        return SamplerOutput(
            sampled_token_ids=sampled_tensor,
            logprobs_tensors=logprobs,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=sampling_mask,
        )

    @profiled("treespark.commit")
    def commit(
        self,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        caches: dict[str, torch.Tensor],
        slot_mappings: dict[str, torch.Tensor],
        kv_graphs: TreeKVCommitGraphs | None = None,
    ) -> None:
        if self.accepted_src == self.accepted_dst:
            return
        # Accepted paths have distinct sources and distinct destinations, so an
        # identity row cannot participate in any other move.
        move_src, move_dst = [], []
        for s, d in zip(self.accepted_src, self.accepted_dst, strict=True):
            if s != d:
                move_src.append(s)
                move_dst.append(d)
        src, dst = async_tensor_h2d(
            [move_src, move_dst], device=hidden_states.device, dtype=torch.long
        ).unbind()
        commit_hidden_rows([hidden_states, *(aux_hidden_states or [])], src, dst)
        with commit_path_range(move_src, move_dst):
            if kv_graphs is not None:
                lo = min(min(move_src), min(move_dst))
                hi = max(max(move_src), max(move_dst))
                if kv_graphs.try_replay(caches, slot_mappings, src, dst, (lo, hi)):
                    return
            commit_kv_eager(caches, slot_mappings, src, dst)


class TreeSparkSpeculator(DSparkSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        assert self.speculative_config.treespark is not None
        self.tree_config = self.speculative_config.treespark
        # Verification uses the tree, not native per-position draft logits.
        self.use_draft_logits = False
        self.target_vocab_size = vllm_config.model_config.get_vocab_size()
        self.trees: dict[str, DraftTree] = {}
        self.latest_drafts: DraftTokenIds | None = None
        self._base_logits = TreeSparkDraftLogits(self.max_num_reqs)
        self._gpu_tree = (
            GreedyTreeExpansion(
                self.tree_config,
                self.max_num_reqs,
                self.num_speculative_steps,
                self.target_vocab_size,
                self._draft_topk,
                device,
            )
            if self.tree_config.gpu_tree_expand
            and self.speculative_config.draft_sample_method == "greedy"
            else None
        )

    def _num_active_context_tokens(
        self, input_batch: InputBatch, dummy_run: bool
    ) -> int:
        if dummy_run or input_batch.treespark is None:
            return input_batch.num_tokens
        return input_batch.treespark.active_context_tokens(input_batch.num_tokens)

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        self._base_logits.reset()
        if self._gpu_tree is not None:
            self._gpu_tree.num_valid_reqs = 0
            if dummy_run or num_speculative_tokens != 0:
                self._gpu_tree.stage_policy(
                    input_batch.num_reqs,
                    input_batch.idx_mapping,
                    num_sampled,
                    temperature,
                    dummy_run=dummy_run,
                )
        draft_tokens = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
        if not dummy_run and not is_profile and num_speculative_tokens != 0:
            if self._gpu_tree is None:
                self._base_logits.mark_valid(input_batch.num_reqs)
            else:
                # Python in _generate_draft does not run on FULL replay.
                self._gpu_tree.num_valid_reqs = input_batch.num_reqs
        return draft_tokens

    @profiled("draft.generate")
    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        indices = self.sample_indices[: num_reqs * self.num_speculative_steps]
        logits = self.model.compute_draft_logits(hidden[indices]).view(
            num_reqs, self.num_speculative_steps, -1
        )
        if self._gpu_tree is None:
            self._base_logits.store(logits)
        else:
            anchors = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
            self._gpu_tree.expand(self.model, logits, anchors)

    def _conditional(
        self,
        base: torch.Tensor,
        depth: int,
        token: int,
        candidates: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        parent = torch.tensor([token], device=base.device)
        markov_embed = self.model.markov_embed(parent)
        if candidates is None:
            logits = base[depth : depth + 1] + self.model.markov_bias(markov_embed)
            if hasattr(self.model, "apply_output_logit_transform"):
                logits = self.model.apply_output_logit_transform(logits)
        else:
            # Native DSpark chooses base-logit candidates before applying the
            # parent-dependent bias. Each tree parent uses that same support.
            values, indices = candidates
            logits = base.new_full((1, base.shape[-1]), -torch.inf)
            logits = self.model.apply_markov_bias_gathered(
                markov_embed,
                logits,
                values[depth : depth + 1],
                indices[depth : depth + 1],
            )
        target_ids = None
        if self.model.draft_id_to_target_id is not None:
            target_ids = self.model.map_draft_to_target(
                torch.arange(logits.shape[-1], device=logits.device)
            )
        return draft_logits_to_target(logits[0], self.target_vocab_size, target_ids)

    @profiled("treespark.publish")
    def publish(
        self, batch: InputBatch, sampler: Sampler, num_sampled: torch.Tensor
    ) -> torch.Tensor:
        if self._gpu_tree is not None:
            result, proposals = self._gpu_tree.consume(batch.num_reqs)
            for req_id, tree in zip(batch.req_ids, proposals, strict=True):
                if tree.tokens:
                    self.trees[req_id] = tree
                else:
                    self.trees.pop(req_id, None)
            self.latest_drafts = DraftTokenIds(
                batch.req_ids, [tree.tokens.copy() for tree in proposals]
            )
            return result

        config = self.tree_config
        draft_sample_method = self.speculative_config.draft_sample_method
        result = torch.zeros(
            (batch.num_reqs, config.max_nodes), dtype=torch.int64, device=self.device
        )
        drafts: list[list[int]] = []
        base_logits = self._base_logits.consume(batch.num_reqs)
        sampled = num_sampled.tolist()
        anchors = self.input_buffers.input_ids[self._anchor_idx[: batch.num_reqs]]
        anchors = anchors.tolist()
        sample_pos = self.sample_pos[: batch.num_reqs * self.num_speculative_steps]
        sample_pos = sample_pos[:: self.num_speculative_steps].tolist()
        load = sum(n > 0 for n in sampled)
        for i, (req_id, slot) in enumerate(
            zip(batch.req_ids, batch.idx_mapping_np, strict=True)
        ):
            self.trees.pop(req_id, None)
            tree = DraftTree()
            if sampled[i] and base_logits is not None:
                temperature = float(sampler.sampling_states.temperature.np[slot])
                # Retained stochastic proposals must not pin other requests'
                # logits from the same batch.
                probabilistic = (
                    temperature > 0 and draft_sample_method == "probabilistic"
                )
                base = base_logits[i].clone() if probabilistic else base_logits[i]
                candidates = None
                if self._draft_topk is not None:
                    candidate_logits = base
                    if self.model.draft_id_to_target_id is None:
                        candidate_logits = draft_logits_to_target(
                            base, self.target_vocab_size
                        )
                    candidates = candidate_logits.topk(
                        min(self._draft_topk, candidate_logits.shape[-1]), dim=-1
                    )
                max_children, theta = config.policy(load, temperature)

                def conditional(
                    depth: int,
                    token: int,
                    base: torch.Tensor = base,
                    candidates: tuple[torch.Tensor, torch.Tensor] | None = candidates,
                ) -> torch.Tensor:
                    return self._conditional(base, depth, token, candidates)

                tree = expand_tree(
                    anchors[i],
                    conditional,
                    temperature,
                    theta,
                    self.num_speculative_steps,
                    config.max_nodes,
                    max_children,
                    config.calibration_a,
                    config.calibration_b,
                    _generator(
                        self.device,
                        int(sampler.sampling_states.seeds.np[slot]),
                        sample_pos[i],
                        drafting=True,
                    ),
                    draft_sample_method=draft_sample_method,
                )
            if tree.tokens:
                self.trees[req_id] = tree
                result[i, : len(tree.tokens)] = torch.tensor(
                    tree.tokens, device=self.device
                )
            drafts.append(tree.tokens.copy())
        self.latest_drafts = DraftTokenIds(batch.req_ids, drafts)
        return result

    @profiled("treespark.prepare_batch")
    def prepare_tree_batch(
        self, batch: InputBatch, scheduled: dict[str, list[int]]
    ) -> TreeSparkBatch | None:
        return TreeSparkBatch.prepare(
            batch,
            self.trees,
            scheduled,
            self.num_speculative_steps,
            async_scheduling=self.vllm_config.scheduler_config.async_scheduling,
        )
