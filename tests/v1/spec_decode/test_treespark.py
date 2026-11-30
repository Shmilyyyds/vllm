# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm.config.speculative import TreeSparkConfig
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.gpu.spec_decode.dspark.cudagraph import TreeAttentionBuffers
from vllm.v1.worker.gpu.spec_decode.dspark.greedy_tree import GreedyTreeExpansion
from vllm.v1.worker.gpu.spec_decode.dspark.kv_commit import (
    TreeKVCommitGraphs,
    _commit_kv_torch,
    commit_kv_eager,
)
from vllm.v1.worker.gpu.spec_decode.dspark.tree import (
    DraftTree,
    draft_logits_to_target,
    expand_tree,
    verify_tree,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=requires_gpu)]


@pytest.mark.parametrize("draft_sample_method", ["greedy", "probabilistic"])
def test_padded_draft_logits_cannot_propose_target_padding(draft_sample_method):
    logits = torch.tensor([2.0, 1.0, 100.0, 101.0])

    def conditional(depth, parent):
        return draft_logits_to_target(logits, 2)

    tree = expand_tree(
        0,
        conditional,
        1.0,
        0.0,
        1,
        2,
        2,
        1.0,
        0.0,
        torch.Generator().manual_seed(0),
        draft_sample_method=draft_sample_method,
    )
    assert sorted(tree.tokens) == [0, 1]


def test_padded_draft_logits_rejection_uses_target_vocabulary():
    logits = torch.cat((torch.tensor([0.9, 0.1]).log(), torch.tensor([100.0])))

    def conditional(depth, parent):
        return draft_logits_to_target(logits, 2)

    tree = DraftTree(
        tokens=[0],
        parents=[0],
        depths=[1],
        conditional=conditional,
        draft_sample_method="probabilistic",
    )
    path, output = verify_tree(
        tree,
        1,
        0,
        torch.tensor([[0.1, 0.9], [0.5, 0.5]]).log(),
        1.0,
        torch.Generator().manual_seed(0),
    )
    # The seeded draw rejects token 0; p-q leaves only target token 1.
    assert path == []
    assert output == [1]


def test_reduced_draft_logits_preserve_target_ids_and_missing_support():
    logits = torch.tensor([[0.75, 0.25], [0.4, 0.6]]).log()
    projected = draft_logits_to_target(logits, 4, torch.tensor([2, 0]))
    expected = torch.tensor([[0.25, 0.0, 0.75, 0.0], [0.6, 0.0, 0.4, 0.0]])
    torch.testing.assert_close(projected.softmax(dim=-1), expected)
    assert projected[:, [1, 3]].isneginf().all()
    with pytest.raises(ValueError, match="requires a target ID mapping"):
        draft_logits_to_target(logits, 4)


def _tree_input_batch(reserved, query_lens, device="cpu", pad=0):
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    n, total = len(reserved), sum(query_lens)
    buffers = InputBuffers(n, total + pad, torch.device(device))
    batch = InputBatch.make_dummy(n, total, buffers, is_padding=False)
    q = np.array([0, *np.cumsum(query_lens)], dtype=np.int32)
    reserved = np.asarray(reserved, dtype=np.int32)
    cu = np.array([0, *np.cumsum(reserved + 1)], dtype=np.int32)
    indices = [
        j for i, r in enumerate(reserved) for j in range(q[i + 1] - r - 1, q[i + 1])
    ]
    return replace(
        batch,
        num_tokens_after_padding=total + pad,
        num_scheduled_tokens=np.asarray(query_lens, dtype=np.int32),
        query_start_loc=torch.from_numpy(q).to(device),
        query_start_loc_np=q,
        seq_lens=torch.tensor(query_lens, device=device, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor(query_lens, dtype=torch.int32),
        expanded_idx_mapping=torch.as_tensor(
            np.repeat(batch.idx_mapping_np, reserved + 1), device=device
        ),
        expanded_local_pos=torch.tensor(
            [j for r in reserved for j in range(r + 1)],
            device=device,
            dtype=torch.int32,
        ),
        input_ids=torch.arange(total + pad, device=device, dtype=torch.int32) % 8,
        positions=torch.arange(100, 100 + total + pad, device=device),
        num_draft_tokens=int(reserved.sum()),
        num_draft_tokens_per_req=reserved,
        logits_indices=torch.tensor(indices, device=device),
        cu_num_logits=torch.from_numpy(cu).to(device),
        cu_num_logits_np=cu,
    )


def _reserved_tree_input_batch(reserved):
    return _tree_input_batch([reserved], [reserved + 1])


@pytest.mark.parametrize("reserved", [2, 4])
@pytest.mark.parametrize("proposed", [None, 0, 1, 3])
def test_tree_batch_async_reserved_slots_do_not_become_tree_nodes(reserved, proposed):
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch

    batch = _reserved_tree_input_batch(reserved)
    req_id = batch.req_ids[0]
    proposal_size = proposed or 0
    tree = DraftTree(
        tokens=[11, 12, 13][:proposal_size],
        parents=[0, 0, 2][:proposal_size],
        depths=[1, 1, 2][:proposal_size],
    )
    proposals = {} if proposed is None else {req_id: tree}
    count = min(reserved, proposed or 0)
    prepared = TreeSparkBatch.prepare(
        batch, proposals, {req_id: [-1] * reserved}, 2, async_scheduling=True
    )
    assert prepared is not None
    assert prepared.valid_node_counts == {0: count}
    assert (0 in prepared.trees) == (count > 0)
    assert prepared.anchor_offsets.tolist() == [0]
    expected_positions = [100, *[100 + d for d in tree.depths[:count]]]
    expected_positions += [100] * (reserved - count)
    assert prepared.positions.tolist() == expected_positions
    # Both a short proposal and a completely missing proposal keep reserved
    # rows for rollback, but those rows can only see the anchor.
    expected_mask = torch.zeros(reserved + 1, reserved + 1, dtype=torch.bool)
    expected_mask[:, 0] = True
    expected_mask[: count + 1, : count + 1] = torch.tensor(tree.attention_mask(count))
    torch.testing.assert_close(prepared.visibility[0], expected_mask)
    assert prepared.logit_depths.tolist() == [0, *tree.depths[:count]] + [0] * (
        reserved - count
    )
    assert not prepared.draft_path_rows[count + 1 :].any()
    assert batch.cu_num_logits_np.tolist() == [0, reserved + 1]
    assert batch.positions.tolist() == list(range(100, 101 + reserved))


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_tree_batch_checks_supplied_tokens_and_preserves_prefix_truncation(
    async_scheduling,
):
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch

    batch = _reserved_tree_input_batch(2)
    req_id = batch.req_ids[0]
    tree = DraftTree(tokens=[11, 12, 13], parents=[0, 0, 2], depths=[1, 1, 2])
    prepared = TreeSparkBatch.prepare(
        batch,
        {req_id: tree},
        {req_id: [11, 12]},
        2,
        async_scheduling=async_scheduling,
    )
    assert prepared is not None and prepared.valid_node_counts == {0: 2}
    assert prepared.positions.tolist() == [100, 101, 101]
    assert prepared.draft_path_rows.tolist() == [[0, 0], [1, 0], [2, 0]]
    for tokens in ([12, 11], [11, -1]):
        with pytest.raises(RuntimeError, match="do not match the proposal"):
            TreeSparkBatch.prepare(
                batch,
                {req_id: tree},
                {req_id: tokens},
                2,
                async_scheduling=async_scheduling,
            )
    if not async_scheduling:
        with pytest.raises(RuntimeError, match="do not match the proposal"):
            TreeSparkBatch.prepare(
                batch,
                {req_id: tree},
                {req_id: [-1, -1]},
                2,
                async_scheduling=False,
            )


def test_tree_batch_mixed_requests_use_global_logit_rows_and_local_anchors():
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch

    base = InputBatch.make_dummy(
        2, 10, InputBuffers(2, 10, torch.device("cpu")), is_padding=False
    )
    query_start = torch.tensor([0, 3, 10], dtype=torch.int32)
    batch = replace(
        base,
        num_scheduled_tokens=np.array([3, 7], dtype=np.int32),
        query_start_loc=query_start,
        query_start_loc_np=query_start.numpy(),
        seq_lens=torch.tensor([3, 7], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([3, 7], dtype=torch.int32),
        positions=torch.tensor([100, 101, 102, 200, 201, 202, 203, 204, 205, 206]),
        num_draft_tokens=4,
        num_draft_tokens_per_req=np.array([0, 4], dtype=np.int32),
        expanded_idx_mapping=torch.tensor([0, 1, 1, 1, 1, 1]),
        expanded_local_pos=torch.tensor([0, 0, 1, 2, 3, 4], dtype=torch.int32),
        logits_indices=torch.tensor([2, 5, 6, 7, 8, 9]),
        cu_num_logits=torch.tensor([0, 1, 6], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 1, 6], dtype=np.int32),
    )
    tree = DraftTree(tokens=[11, 12, 13], parents=[0, 0, 2], depths=[1, 1, 2])
    req_id = batch.req_ids[1]
    prepared = TreeSparkBatch.prepare(
        batch, {req_id: tree}, {req_id: [-1] * 4}, 2, async_scheduling=True
    )
    assert prepared is not None
    assert prepared.valid_node_counts == {1: 3}
    assert prepared.anchor_offsets.tolist() == [-1, 2]
    assert not prepared.visibility[0].any()
    assert prepared.positions.tolist() == [
        100,
        101,
        102,
        200,
        201,
        202,
        203,
        203,
        204,
        202,
    ]
    assert prepared.logit_depths.tolist() == [0, 0, 1, 1, 2, 0]
    assert prepared.draft_path_rows.tolist() == [
        [0, 0],
        [0, 0],
        [2, 0],
        [3, 0],
        [3, 4],
        [0, 0],
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_tree_attention_buffers_replace_tree_data_without_replacing_storage(device):
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch

    buffers = TreeAttentionBuffers(4, 17, torch.device(device), max_num_tokens=1350)
    addresses = tuple(
        t.data_ptr()
        for t in (buffers.visibility, buffers.anchor_offsets, buffers.positions)
    )
    chain = DraftTree([1, 2, 3], [0, 1, 2], [1, 2, 3])
    branch = DraftTree([1, 2, 3], [0, 0, 2], [1, 1, 2])

    def prepare(batch, proposals, reserved):
        trees = {
            k: t for k, t in zip(batch.req_ids, proposals, strict=True) if t is not None
        }
        sched = {k: [-1] * r for k, r in zip(batch.req_ids, reserved, strict=True)}
        tree = TreeSparkBatch.prepare(batch, trees, sched, 3, async_scheduling=True)
        assert tree is not None
        return tree

    snapshots = []
    for reserved, queries, proposals, pad in (
        ([3], [4], [chain], 4),
        # Ordinary prefill, an unused reservation, and a missing tree.
        ([0, 4, 2], [3, 7, 3], [None, branch, None], 5),
        # Exercise multi-tile visibility and both the body and tail of long queries.
        ([0, 12, 0], [800, 17, 55], [None, branch, None], 460),
        ([1], [3], [chain], 3),
    ):
        batch = _tree_input_batch(reserved, queries, device, pad)
        tree = prepare(batch, proposals, reserved)
        ref = prepare(
            _tree_input_batch(reserved, queries, "cpu", pad), proposals, reserved
        )
        base = batch.positions.clone()
        buffers.stage(tree, batch.positions, batch.num_tokens)
        n, w = len(queries), max(reserved) + 1
        vis = torch.zeros(4, 18, 18, dtype=torch.bool)
        vis[:n, :w, :w] = ref.visibility
        offsets = torch.full((4,), -1)
        offsets[:n] = ref.anchor_offsets
        pos = ref.positions.clone()
        pos[batch.num_tokens :] = 0
        actual = tree.positions[: batch.num_tokens]
        if device == "cuda" and torch.version.cuda is not None and HAS_TRITON:
            assert actual.data_ptr() == buffers.positions.data_ptr()
            assert {
                "visibility",
                "anchor_offsets",
                "draft_path_rows",
                "logit_depths",
            }.isdisjoint(vars(tree))
        snapshots.extend(
            [
                (buffers.visibility.clone(), vis),
                (buffers.anchor_offsets.clone(), offsets),
                (buffers.positions[: len(pos)].clone(), pos),
                (actual.clone(), pos[: batch.num_tokens]),
                (batch.positions.clone(), base),
            ]
        )
    # Include a tree-free step after the mixed batch, without synchronizing first.
    buffers.stage(None, batch.positions, batch.num_tokens)
    assert not buffers.visibility.any() and (buffers.anchor_offsets == -1).all()
    assert torch.equal(buffers.positions[: batch.num_tokens], base[: batch.num_tokens])
    assert not buffers.positions[batch.num_tokens : len(base)].any()
    for actual, expected in snapshots:
        assert torch.equal(actual.cpu(), expected.cpu())
    assert addresses == tuple(
        t.data_ptr()
        for t in (buffers.visibility, buffers.anchor_offsets, buffers.positions)
    )


def test_tree_attention_positions_clear_padding_without_changing_draft_positions():
    buffers = TreeAttentionBuffers(1, 3, torch.device("cpu"), max_num_tokens=8)
    positions = torch.arange(8)
    buffers.stage(None, positions)
    buffers.stage(None, positions, num_actual_tokens=3)
    torch.testing.assert_close(
        buffers.positions, torch.tensor([0, 1, 2, 0, 0, 0, 0, 0])
    )
    torch.testing.assert_close(positions, torch.arange(8))


class _TransitionHead(torch.nn.Module):
    """Small parent-dependent head with both DSpark projection interfaces."""

    def __init__(self, target_vocab, draft_vocab, mapping=None):
        super().__init__()
        rng = torch.Generator().manual_seed(917)
        self.markov_embed = torch.nn.Embedding.from_pretrained(
            torch.randn(target_vocab, 3, generator=rng)
        )
        self.register_buffer("weight", torch.randn(3, draft_vocab, generator=rng))
        self.register_buffer("draft_id_to_target_id", mapping)

    def markov_bias(self, embed):
        return embed @ self.weight

    def apply_output_logit_transform(self, logits):
        return logits * 0.8

    def apply_markov_bias_gathered(self, embed, out, values, indices):
        return out.scatter_(
            1, indices, values + self.markov_bias(embed).gather(1, indices)
        )

    def map_draft_to_target(self, ids):
        return self.draft_id_to_target_id[ids]


def _tree_paths(tree):
    paths = [()]
    for i, (token, parent, depth) in enumerate(
        zip(tree.tokens, tree.parents, tree.depths, strict=True)
    ):
        assert 0 <= parent <= i
        path = (*paths[parent], token)
        assert len(path) == depth
        paths.append(path)
    assert len(set(paths)) == len(paths)
    return set(paths[1:])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "layout,topk,children,theta,beam",
    [
        ("full", None, 1, 0.0, 8),
        ("full", None, 1, 0.2, 8),
        ("full", None, 8, 0.0, 16),
        ("full", None, 8, 0.05, 8),
        ("padded", None, 8, 0.05, 16),
        ("padded", 3, 8, 0.0, 16),
        ("reduced", None, 8, 0.05, 16),
        ("reduced", 3, 8, 0.0, 16),
    ],
)
def test_greedy_expansion_matches_host_paths(
    device, layout, topk, children, theta, beam
):
    config = TreeSparkConfig(
        max_nodes=16, max_children=children, theta=theta, beam_width=beam
    )
    vocab = 19
    mapping = torch.tensor([14, 1, 17, 4, 9]) if layout == "reduced" else None
    physical = {"full": vocab, "padded": vocab + 3, "reduced": 5}[layout]
    head = _TransitionHead(vocab, physical, mapping)
    rng = torch.Generator().manual_seed(123)
    depth = 7
    base = torch.randn(3, depth, physical, generator=rng) * 2
    base[..., vocab:] = 1000  # Padding would win even candidate preselection.
    anchors = torch.tensor([0, 7, 1])
    expansion = GreedyTreeExpansion(config, 3, depth, vocab, topk, torch.device(device))
    expansion.stage_policy(
        3,
        torch.arange(3, device=device),
        torch.tensor([2, 1, 0], device=device),
        torch.zeros(3, device=device),
        dummy_run=False,
    )
    expansion.expand(
        _TransitionHead(vocab, physical, mapping).to(device),
        base.to(device),
        anchors.to(device),
    )
    expansion.num_valid_reqs = 3
    published, trees = expansion.consume(3)
    for i in range(2):

        def conditional(d, token, row=base[i]):
            bias = head.markov_bias(head.markov_embed(torch.tensor(token)))
            logits = row[d] + bias
            if topk is None:
                logits = head.apply_output_logit_transform(logits)
            else:
                support = row[d, :vocab].topk(topk).indices
                logits = torch.full_like(logits, -torch.inf).scatter_(
                    0, support, logits[support]
                )
            return draft_logits_to_target(logits, vocab, mapping)

        reference = expand_tree(
            int(anchors[i]),
            conditional,
            0.0,
            theta,
            depth,
            config.max_nodes,
            children,
            config.calibration_a,
            config.calibration_b,
            rng,
        )
        assert _tree_paths(trees[i]) == _tree_paths(reference)
        count = len(trees[i].tokens)
        assert published[i].tolist() == trees[i].tokens + [0] * (
            config.max_nodes - count
        )
    assert trees[2] == DraftTree() and not published[2].any()


@pytest.mark.parametrize("device", DEVICES)
def test_greedy_expansion_gathered_ties_use_draft_vocab_order(device):
    vocab = 16
    config = TreeSparkConfig(max_nodes=1, max_children=1, theta=0)
    head = _TransitionHead(vocab, vocab).to(device)
    head.weight.zero_()
    base = torch.full((1, 1, vocab), -torch.inf, device=device)
    base[0, 0, [2, 3, 4, 7, 12, 15]] = 0
    expansion = GreedyTreeExpansion(config, 1, 1, vocab, 6, torch.device(device))
    expansion.expand(head, base, torch.tensor([0], device=device))
    expansion.num_valid_reqs = 1
    _, (tree,) = expansion.consume(1)
    # The heap runs topk on this conditional in vocabulary order. Running it
    # again on the six compacted columns can pick a different tied token.
    assert tree.tokens == base[0, 0].log_softmax(-1).topk(1).indices.tolist()


def test_greedy_expansion_narrow_beam_limits_parents_not_siblings():
    config = TreeSparkConfig(max_nodes=6, max_children=2, beam_width=1, theta=0)
    expansion = GreedyTreeExpansion(config, 1, 2, 2, None, torch.device("cpu"))
    head = _TransitionHead(2, 2)
    head.weight.zero_()
    expansion.expand(head, torch.tensor([[[2.0, 0.0], [2.0, 0.0]]]), torch.tensor([0]))
    expansion.num_valid_reqs = 1
    _, (tree,) = expansion.consume(1)
    # Both root children are proposals, but only token 0 gets to be a parent.
    assert _tree_paths(tree) == {(0,), (1,), (0, 0), (0, 1)}


def test_greedy_policy_matches_first_hit_chain_override_and_dummy_padding():
    import math

    config = TreeSparkConfig(
        theta=0.03, theta_ladder=[(2, 0.1, 0.2), (2, 0.5, 0.7)], chain_min_batch_size=3
    )
    expansion = GreedyTreeExpansion(config, 4, 7, 19, None, torch.device("cpu"))
    slots, temps = torch.tensor([2, 0, 1]), torch.tensor([0.8, 0.1, 0.0])
    for sampled in ([0, 0, 0], [2, 0, 1], [1, 1, 1], [1, 0, 1]):
        expansion.stage_policy(3, slots, torch.tensor(sampled), temps, dummy_run=False)
        assert expansion.active.tolist() == [*(s > 0 for s in sampled), False]
        for row, slot in enumerate(slots):
            k, theta = config.policy(sum(s > 0 for s in sampled), float(temps[slot]))
            assert expansion.child_limit[row] == k
            assert expansion.log_cutoff[row] == (
                math.log(theta) if theta else -math.inf
            )
    empty = torch.empty(0)
    expansion.stage_policy(1, empty, empty, empty, dummy_run=True)
    assert expansion.active.tolist() == [True, False, False, False]
    assert expansion.log_cutoff[0].isneginf() and expansion.child_limit[0] == 8


def test_greedy_score_ties_and_near_unit_probability_keep_valid_prefixes():
    head = _TransitionHead(4, 4)
    anchors = torch.tensor([-1, 100])  # Profiling/padding inputs must be safe.
    base = torch.zeros(2, 4, 4)
    config = TreeSparkConfig(max_nodes=7, max_children=2, theta=0, calibration_b=1000)
    expansion = GreedyTreeExpansion(config, 2, 4, 4, None, torch.device("cpu"))
    expansion.expand(head, base, anchors)
    expansion.num_valid_reqs = 2
    _, trees = expansion.consume(2)
    for tree in trees:
        assert len(_tree_paths(tree)) == 7
        assert tree.depths == [1, 1, 2, 2, 2, 2, 3]

    # With a point mass the reference clamps p to 1 - 1e-9 in double.
    # Float32 would round the clamp to 1 and incorrectly pass theta=1.
    config = TreeSparkConfig(theta=1, calibration_a=1, calibration_b=0)
    expansion = GreedyTreeExpansion(config, 2, 4, 4, None, torch.device("cpu"))
    expansion.stage_policy(
        2, torch.arange(2), torch.ones(2), torch.zeros(2), dummy_run=False
    )
    base[..., 1:] = -torch.inf
    expansion.expand(head, base, anchors)
    expansion.num_valid_reqs = 2
    assert expansion.consume(2)[1] == [DraftTree(), DraftTree()]


@requires_gpu
def test_greedy_cuda_graph_refreshes_variable_trees_and_padded_requests():
    device = torch.device("cuda")
    config = TreeSparkConfig(
        max_nodes=15,
        max_children=4,
        theta=1,
        calibration_a=1,
        calibration_b=0,
        theta_ladder=[(2, 0, 0), (2, 0.5, 0.12)],
        chain_min_batch_size=2,
    )
    head = _TransitionHead(4, 4).to(device)
    head.weight.mul_(0.025)  # At theta=0.12 only the four root edges survive.
    graph_out, eager = [
        GreedyTreeExpansion(config, 2, 4, 4, None, device) for _ in range(2)
    ]
    base = torch.zeros(2, 4, 4, device=device)
    anchors = torch.zeros(2, device=device, dtype=torch.long)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph_out.expand(head, base, anchors)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out.expand(head, base, anchors)
    assert graph_out.consume(2)[1] == [
        DraftTree(),
        DraftTree(),
    ]  # Warmup isn't a proposal.
    ptr = graph_out.packed.data_ptr()
    for i, (temp, sampled, lengths) in enumerate(
        [
            (1.0, [1, 1], [4, 4]),  # Load forces a chain despite theta=1.
            (0.5, [2], [4]),
            (1.0, [1], [0]),
            (0.0, [0, 2], [0, 15]),
            (0.0, [1], [15]),
        ]
    ):
        n = len(sampled)
        anchors.copy_(torch.tensor([i % 4, (i + 1) % 4], device=device))
        base.zero_()[..., i % 4] = 0.1
        for output in (graph_out, eager):
            output.stage_policy(
                n,
                torch.arange(n, device=device),
                torch.tensor(sampled, device=device),
                torch.full((2,), temp, device=device),
                dummy_run=False,
            )
        graph.replay()
        eager.expand(head, base, anchors)
        torch.testing.assert_close(graph_out.packed, eager.packed)
        assert graph_out.packed.data_ptr() == ptr
        assert graph_out.counts.flatten().tolist() == lengths + [0] * (2 - n)
        graph_out.num_valid_reqs = n
        tokens, trees = graph_out.consume(n)
        assert [len(_tree_paths(tree)) for tree in trees] == lengths
        if all(sampled) and n == 2:
            assert all(tree.parents == [0, 1, 2, 3] for tree in trees)
        for row, count in zip(tokens, lengths, strict=True):
            assert not row[count:].any()
        # A skipped proposal must not republish the previous graph output.
        empty, trees = graph_out.consume(n)
        assert not empty.any() and trees == [DraftTree() for _ in range(n)]


def test_draft_logits_keep_storage_and_limit_consumption_to_the_current_batch():
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkDraftLogits

    logits = TreeSparkDraftLogits(max_num_reqs=3)
    first = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    logits.store(first)
    logits.mark_valid(3)
    output = logits.consume(3)
    assert output is not None
    torch.testing.assert_close(output, first)
    data_ptr = output.data_ptr()
    retained = output[0].clone()

    second = torch.full((1, 2, 4), -1.0)
    logits.store(second)
    logits.mark_valid(1)
    output = logits.consume(1)
    assert output is not None
    assert output.data_ptr() == data_ptr
    torch.testing.assert_close(output, second)
    torch.testing.assert_close(retained, first[0])
    assert logits.consume(1) is None


def test_draft_logits_discard_warmup_and_skipped_proposals():
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkDraftLogits

    logits = TreeSparkDraftLogits(max_num_reqs=3)
    logits.store(torch.zeros(3, 2, 4))
    assert logits.consume(3) is None
    logits.mark_valid(2)
    logits.reset()
    assert logits.consume(2) is None
    logits.mark_valid(2)
    with pytest.raises(ValueError, match="different batch"):
        logits.consume(3)
    assert logits.consume(2) is None


@requires_gpu
def test_draft_logits_cuda_graph_replay_refreshes_output_after_consumption():
    """Different graph sizes write the same output storage on every replay."""
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkDraftLogits

    logits = TreeSparkDraftLogits(max_num_reqs=3)
    inputs = {
        num_reqs: torch.zeros(num_reqs, 2, 4, device="cuda") for num_reqs in (1, 3)
    }
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for source in inputs.values():
            logits.store(source)
    torch.cuda.current_stream().wait_stream(stream)
    for num_reqs, source in inputs.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits.store(source)
        graphs[num_reqs] = graph

    assert logits.values is not None
    data_ptr = logits.values.data_ptr()
    for step, (capture_reqs, actual_reqs) in enumerate(((3, 2), (1, 1), (3, 3))):
        source = inputs[capture_reqs]
        source.fill_(step + 1)
        graphs[capture_reqs].replay()
        logits.mark_valid(actual_reqs)
        output = logits.consume(actual_reqs)
        assert output is not None
        assert output.data_ptr() == data_ptr
        torch.testing.assert_close(output, source[:actual_reqs])
        assert logits.consume(actual_reqs) is None


def test_tree_verifies_a_noncontiguous_path():
    tree = DraftTree(tokens=[1, 2, 3, 4], parents=[0, 0, 1, 2], depths=[1, 1, 2, 2])
    assert tree.attention_mask(4) == [
        [True, False, False, False, False],
        [True, True, False, False, False],
        [True, False, True, False, False],
        [True, True, False, True, False],
        [True, False, True, False, True],
    ]
    logits = torch.zeros(5, 6)
    logits[0, 2] = logits[2, 4] = logits[4, 5] = 1.0
    path, output = verify_tree(tree, 4, 0, logits, 0.0, torch.Generator())
    assert verify_tree(
        tree, 4, 0, logits, 0.0, None, greedy_tokens=logits.argmax(-1).tolist()
    ) == (path, output)
    assert path == [2, 4]
    assert output == [2, 4, 5]


def _tree_verify_sampler(batch, depth, temps, bias_first=False):
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    n, device = batch.num_reqs, batch.input_ids.device
    states = RequestState(n, 256, 32, depth, 8, device)
    for r, req_id in enumerate(batch.req_ids):
        prefill = int(batch.prefill_len_np[r]) if batch.is_prefilling_np[r] else 1
        states.add_request(req_id, prefill, [0] * prefill, int(prefill == 1), 16)
    states.apply_staged_writes()
    # RequestState allocates the last slot first; use the actual slot's seed.
    slots = [states.req_id_to_index[r] for r in batch.req_ids]
    batch.idx_mapping_np = np.asarray(slots, dtype=np.int32)
    batch.idx_mapping = torch.tensor(slots, device=device)
    batch.expanded_idx_mapping = batch.idx_mapping[batch.expanded_idx_mapping]
    sampler = Sampler(VllmConfig(), n, 8, device, states, num_speculative_tokens=depth)
    for r, slot in enumerate(slots):
        sampler.add_request(
            slot,
            SamplingParams(
                temperature=temps[r],
                seed=42 + r,
                logit_bias={2: 5.0} if r == 0 and bias_first else None,
            ),
        )
    sampler.apply_staged_writes()
    return sampler


@requires_cuda
@pytest.mark.parametrize("mixed", [False, True])
def test_verify_batch_matches_full_root_sampler_and_rowwise_tree_walk(mixed):
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import (
        TreeSparkBatch,
        _generator,
    )

    device = torch.device("cuda")
    reserved = [3, 0, 2, 2] if mixed else [3]
    batch = _tree_input_batch(reserved, [5, 3, 4, 3] if mixed else [5], device, pad=3)
    n = batch.num_reqs
    temps = [0.0, 0.75, 1.5, 1.0][:n]
    sampler = _tree_verify_sampler(batch, 2, temps, bias_first=mixed)
    tree = DraftTree([1, 2, 3], [0, 0, 2], [1, 1, 2])
    proposals = {batch.req_ids[0]: tree}
    if mixed:
        proposals[batch.req_ids[2]] = tree
        anchor = int(batch.input_ids[batch.logits_indices[batch.cu_num_logits_np[3]]])

        def conditional(depth, parent):
            assert depth == 0 and parent == anchor
            return torch.zeros(8, device=device)

        proposals[batch.req_ids[3]] = DraftTree(
            [1, 2], [0, 0], [1, 1], conditional, "probabilistic"
        )
    scheduled = {r: [-1] * k for r, k in zip(batch.req_ids, reserved)}
    batch_tree = TreeSparkBatch.prepare(
        batch, proposals, scheduled, 2, async_scheduling=True
    )
    assert batch_tree is not None
    # Compute the pre-optimization reference using non-staged attention positions.
    logits = torch.randn(
        (len(batch.logits_indices), 8),
        device=device,
        generator=torch.Generator(device=device).manual_seed(19),
    )
    logits[0, 1] = 3.0
    logits[0, 2] = 2.0 if mixed else 4.0
    logits[2, 3] = 20.0
    ref_tree = TreeSparkBatch.prepare(
        batch, proposals, scheduled, 2, async_scheduling=True
    )
    assert ref_tree is not None
    positions = ref_tree.positions[batch.logits_indices]
    inputs = batch.input_ids[batch.logits_indices]
    processed = logits
    if mixed:
        processed = sampler.apply_sampling_params(
            logits,
            batch.expanded_idx_mapping,
            batch.idx_mapping,
            batch.idx_mapping_np,
            positions,
            inputs,
            ref_tree.logit_depths,
            batch.seq_lens_cpu_upper_bound.numpy(),
            draft_path_rows=ref_tree.draft_path_rows,
        )
    roots = batch.cu_num_logits[:-1].long()
    ss = sampler.sampling_states
    ordinary = gumbel_sample(
        processed[roots],
        batch.idx_mapping,
        ss.temperature.gpu,
        ss.seeds.gpu,
        positions[roots],
        apply_temperature=False,
        is_drafting=False,
        use_fp64=sampler.use_fp64_gumbel,
    ).tolist()
    expected, src, dst = [], [], []
    for r in range(n):
        start, stop = batch.cu_num_logits_np[r : r + 2].tolist()
        path, tokens = [], [ordinary[r]]
        if reserved[r]:
            path, tokens = verify_tree(
                proposals[batch.req_ids[r]],
                reserved[r],
                int(inputs[start]),
                processed[start:stop],
                temps[r],
                _generator(device, 42 + r, int(positions[start]), drafting=False),
            )
        anchor_row = int(batch.query_start_loc_np[r + 1]) - reserved[r] - 1
        src.extend(anchor_row + j for j in path)
        dst.extend(range(anchor_row + 1, anchor_row + len(path) + 1))
        expected.append(tokens + [-1] * (3 - len(tokens)))
    buffers = TreeAttentionBuffers(n, max(reserved), device, len(batch.positions))
    buffers.stage(batch_tree, batch.positions, batch.num_tokens)
    out = batch_tree.verify(logits, batch, sampler, 2)
    assert out.sampled_token_ids.tolist() == expected
    lengths = [sum(token >= 0 for token in row) for row in expected]
    assert out.num_sampled.tolist() == lengths
    assert out.num_rejected.tolist() == [
        1 + k - length for k, length in zip(reserved, lengths, strict=True)
    ]
    assert batch_tree.accepted_src == src and batch_tree.accepted_dst == dst
    assert src[:2] != dst[:2]  # exercise a non-identity greedy commit
    if not mixed:
        assert {"logit_depths", "draft_path_rows"}.isdisjoint(vars(batch_tree))


@requires_cuda
@pytest.mark.parametrize(
    ("reserved", "lengths", "accepted", "prefill", "active"),
    [
        ([16], [17], [3], [], 4),
        ([16], [17], [0], [], 1),  # Reserved placeholders, no proposal.
        ([16, 0], [17, 5], [3, 0], [1], 22),
        ([0, 12], [5, 13], [0, 2], [0], 8),
        ([16, 12], [17, 13], [3, 2], [], 20),  # Keep the first tree's holes.
        ([16], [17], [3], [0], 17),  # An unfinished prefill rejects no rows.
    ],
)
def test_verify_only_trims_the_last_committed_context_suffix(
    reserved, lengths, accepted, prefill, active
):
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch

    batch = _tree_input_batch(reserved, lengths, "cuda")
    for r in prefill:
        batch.is_prefilling_np[r] = True
        batch.prefill_len_np[r] = lengths[r] + 1
    sampler = _tree_verify_sampler(batch, 7, [0.0] * len(reserved))
    scheduled = {rid: [-1] * k for rid, k in zip(batch.req_ids, reserved)}
    proposals = {}
    logits = torch.zeros(len(batch.logits_indices), 8, device="cuda")
    for r, k in enumerate(accepted):
        if k:
            proposals[batch.req_ids[r]] = DraftTree(
                [1] * k, list(range(k)), list(range(1, k + 1))
            )
            start = batch.cu_num_logits_np[r]
            logits[start : start + k, 1] = 10
    tree = TreeSparkBatch.prepare(batch, proposals, scheduled, 7, async_scheduling=True)
    assert (
        tree is not None
        and tree.active_context_tokens(batch.num_tokens) == batch.num_tokens
    )
    result = tree.verify(logits, batch, sampler, 7)
    assert tree.active_context_tokens(batch.num_tokens) == active
    assert active == batch.num_tokens - result.num_rejected[-1].item()


@pytest.mark.parametrize(
    ("num_live", "expected_eager"),
    [(4, None), (8, None), (12, (8, 12)), (0, None)],
    ids=["rejected-suffix", "exact-fit", "prefill-tail", "dummy"],
)
def test_replay_context_slots_preserve_holes_and_split_eager_kv(
    num_live, expected_eager
):
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        _prepare_replay_context_slots,
    )

    # Two KV groups, a hole in an earlier request, and stale slots from a
    # larger step. Only graph-owned padding may be overwritten.
    slots = torch.arange(2 * 21).reshape(2, 21)
    slots[:, 2] = PAD_SLOT_ID
    expected = slots.clone()
    expected[:, num_live:8] = PAD_SLOT_ID
    assert _prepare_replay_context_slots(slots, 8, num_live) == expected_eager
    assert torch.equal(slots, expected)


def test_stochastic_tree_replays_without_replacement_after_rejection():
    # p always emits token 1. If the first proposal is 0, its rejection
    # must leave token 1 as the next proposal's entire support.
    def conditional(depth: int, parent: int) -> torch.Tensor:
        return torch.zeros(2)

    tree = DraftTree(
        tokens=[0, 1],
        parents=[0, 0],
        depths=[1, 1],
        conditional=conditional,
        draft_sample_method="probabilistic",
    )
    logits = torch.tensor([[-torch.inf, 0.0], [0.0, -torch.inf], [0.0, -torch.inf]])
    path, output = verify_tree(tree, 2, 0, logits, 1.0, torch.Generator())
    assert path == [2]
    assert output == [1, 0]
    path, output = verify_tree(tree, 1, 0, logits, 1.0, torch.Generator())
    assert path == []
    assert output == [1]


def test_stochastic_tree_admission_uses_the_pre_draw_bound():
    def conditional(depth: int, parent: int) -> torch.Tensor:
        return torch.tensor([0.1, 0.0])

    # The calibrated distribution is the identity with a=1 and b=0.
    # Both tokens can be drawn first, but admission uses max q > 0.5.
    first_tokens = set()
    for seed in range(16):
        tree = expand_tree(
            0,
            conditional,
            1.0,
            0.5,
            1,
            2,
            2,
            1.0,
            0.0,
            torch.Generator().manual_seed(seed),
            draft_sample_method="probabilistic",
        )
        assert tree.tokens
        first_tokens.add(tree.tokens[0])
    assert first_tokens == {0, 1}


@pytest.mark.parametrize("draft_sample_method", ["greedy", "probabilistic"])
def test_tree_draft_policy_preserves_greedy_target_branching(draft_sample_method):
    def conditional(depth: int, parent: int) -> torch.Tensor:
        return torch.tensor([3.0, 2.0, 1.0])

    tree = expand_tree(
        0,
        conditional,
        0.0,
        0.0,
        2,
        6,
        2,
        1.0,
        0.0,
        torch.Generator(),
        draft_sample_method=draft_sample_method,
    )
    assert tree.tokens == [0, 0, 1, 1, 0, 1]
    assert tree.parents == [0, 1, 0, 1, 3, 3]
    assert tree.depths == [1, 2, 1, 2, 2, 2]
    assert tree.conditional is None


def test_tree_greedy_drafting_does_not_follow_the_target_temperature():
    def conditional(depth: int, parent: int) -> torch.Tensor:
        return torch.tensor([0.4, 0.3, 0.2, 0.1]).log()

    sampled_first = set()
    for seed in range(64):
        greedy = expand_tree(
            0,
            conditional,
            0.8,
            0.0,
            1,
            3,
            3,
            1.0,
            0.0,
            torch.Generator().manual_seed(seed),
            draft_sample_method="greedy",
        )
        assert greedy.tokens == [0, 1, 2]
        assert greedy.parents == [0, 0, 0]
        assert greedy.conditional is None
        probabilistic = expand_tree(
            0,
            conditional,
            0.8,
            0.0,
            1,
            3,
            3,
            1.0,
            0.0,
            torch.Generator().manual_seed(seed),
            draft_sample_method="probabilistic",
        )
        assert len(probabilistic.tokens) == len(set(probabilistic.tokens)) == 3
        assert probabilistic.conditional is conditional
        sampled_first.add(probabilistic.tokens[0])
    assert sampled_first == {0, 1, 2, 3}


@pytest.mark.parametrize("draft_sample_method", ["greedy", "probabilistic"])
@pytest.mark.parametrize("temperature", [0.5, 1.3])
def test_tree_truncated_drafts_preserve_the_target_distribution(
    draft_sample_method, temperature
):
    """Both siblings must preserve p, including p's mass outside draft top-k."""
    draft_logits = torch.tensor([0.65, 0.35, 0.0]).log()

    def conditional(depth: int, parent: int) -> torch.Tensor:
        return draft_logits

    p = torch.tensor([0.2, 0.3, 0.5])
    target_logits = p.log().expand(3, -1)
    proposal_generator = torch.Generator().manual_seed(17)
    verifier_generator = torch.Generator().manual_seed(29)
    counts = torch.zeros(3, dtype=torch.int64)
    accepted = torch.zeros_like(counts)
    trials = 8192
    for _ in range(trials):
        tree = expand_tree(
            0,
            conditional,
            temperature,
            0.0,
            1,
            4,
            4,
            1.0,
            0.0,
            proposal_generator,
            draft_sample_method=draft_sample_method,
        )
        # A projection with only two finite logits cannot create extra siblings.
        assert sorted(tree.tokens) == [0, 1]
        path, tokens = verify_tree(
            tree, 2, 0, target_logits, temperature, verifier_generator
        )
        counts[tokens[0]] += 1
        if path:
            assert len(path) == 1 and tree.tokens[path[0] - 1] == tokens[0]
            accepted[tokens[0]] += 1
        else:
            assert tokens == [2]
    # Fixed seeds; 0.025 exceeds four standard errors at this sample count.
    torch.testing.assert_close(counts / trials, p, atol=0.025, rtol=0)
    torch.testing.assert_close(accepted[:2] / trials, p[:2], atol=0.025, rtol=0)
    assert accepted[2] == 0


def _commit_cache(device):
    # Flex storage is token-major physically, but indexed as (B, H, N, C).
    return (
        torch.arange(4 * 4 * 2 * 3, device=device, dtype=torch.float32)
        .reshape(4, 4, 2, 3)
        .transpose(1, 2)
        .to(torch.bfloat16)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_kv_commit_eager_snapshots_overlaps_and_moves_shared_storage_once(device):
    cache = _commit_cache(device)
    before = cache.clone()
    slots = torch.tensor([12, 9, 2, 7, 0, 15], device=device)
    # Swap logical rows 1 and 2 (cross-page) and copy another branch to row 3.
    # An alias is neither moved twice nor required to have a separate slot map.
    src = torch.tensor([2, 1, 5], device=device)
    dst = torch.tensor([1, 2, 3], device=device)
    commit_kv_eager({"a": cache, "alias": cache.detach()}, {"a": slots}, src, dst)
    expected = before.clone()
    for source, dest in [(2, 9), (9, 2), (15, 7)]:
        sb, so = divmod(source, 4)
        db, do = divmod(dest, 4)
        expected[db, :, do] = before[sb, :, so]
    assert torch.equal(cache, expected)


@requires_cuda
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("path", [[2, 1, 5], [2, 3, 4], [1, 2, 3], [1, 2, 5]])
def test_commit_hidden_and_kv_match_snapshot_and_replay_only_real_moves(path, graph):
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch

    device = torch.device("cuda")
    batch = _tree_input_batch([5], [6], device)
    tree = TreeSparkBatch.prepare(
        batch, {}, {batch.req_ids[0]: [-1] * 5}, 3, async_scheduling=True
    )
    tree.accepted_src, tree.accepted_dst = path, [1, 2, 3]
    src, dst = (torch.tensor(rows, device=device) for rows in (path, tree.accepted_dst))
    # Include arbitrary bit patterns (signed zero, NaNs), not just numeric equality.
    storage = (
        (torch.arange(4 * 4 * 2 * 133, device=device) * 19)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    cache = storage.view(4, 4, 2, 133).transpose(1, 2)
    caches = {"a": cache, "alias": cache.detach(), "b": cache.flip((0,))}
    a = cache.clone()
    ref = {"a": a, "alias": a.detach(), "b": caches["b"].clone()}
    slots = dict.fromkeys(caches, torch.tensor([12, 9, 2, 7, 0, 15], device=device))
    _commit_kv_torch(ref, slots, src, dst)
    hidden = [
        (torch.arange(6 * 522, device=device, dtype=torch.float32) + i).reshape(6, 522)[
            :, ::2
        ]
        for i in range(3)
    ]
    expected = [h.index_copy(0, dst, h.index_select(0, src)) for h in hidden]
    # Limit the captured bucket to the *filtered* length: replaying the original
    # three rows would miss the graph in the partial-identity case.
    moves = sum(a != b for a, b in zip(path, tree.accepted_dst))
    graphs = (
        TreeKVCommitGraphs.capture(caches, max(1, moves), 6, torch.cuda.Stream())
        if graph
        else None
    )
    tree.commit(hidden[0], hidden[1:], caches, slots, graphs)
    assert all(
        torch.equal(t.view(torch.int16), ref[name].view(torch.int16))
        for name, t in caches.items()
    )
    assert all(torch.equal(x, y) for x, y in zip(hidden, expected))
    if graph:
        assert graphs is not None and graphs.stats()["replays"] == int(moves > 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["nonuniform", "separate_slots", "long_path"])
def test_kv_commit_incompatible_layout_or_slots_match_torch(device, case):
    cache = torch.arange(8 * 4 * 2 * 7, dtype=torch.float32, device=device).reshape(
        8, 2, 4, 7
    )
    other = cache.clone() if case != "nonuniform" else cache[:, :1].to(torch.float16)
    caches = {"a": cache, "b": other}
    expected = {key: t.clone() for key, t in caches.items()}
    slots = torch.arange(32, device=device)
    mappings = {
        "a": slots,
        "b": slots.flip((0,)) if case == "separate_slots" else slots,
    }
    dst = torch.arange(17 if case == "long_path" else 3, device=device)
    src = dst.roll(1)
    _commit_kv_torch(expected, mappings, src, dst)
    commit_kv_eager(caches, mappings, src, dst)
    assert all(torch.equal(t, expected[key]) for key, t in caches.items())


@requires_cuda
def test_kv_commit_graph_refreshes_paths_and_slots_and_preserves_other_rows():
    cache = _commit_cache("cuda")
    other = cache.flip((0,))
    caches = {"a": cache, "alias": cache.detach(), "b": other}
    a, b = cache.clone(), other.clone()
    reference = {"a": a, "alias": a.detach(), "b": b}
    graphs = TreeKVCommitGraphs.capture(caches, 8, 12, torch.cuda.Stream())
    assert graphs is not None
    assert torch.equal(cache, a) and torch.equal(other, b)  # capture is not a commit

    # Same bucket twice with different rows and different physical pages, then
    # switch exact buckets. Queue snapshots without a host sync between replays.
    paths = [[2, 1, 5], [1, 4, 7], *[list(range(2, 2 + n)) for n in range(1, 8)]]
    snapshots = []
    for i, path in enumerate(paths):
        src = torch.tensor(path, device="cuda")
        dst = torch.arange(1, len(path) + 1, device="cuda")
        live = (torch.arange(12, device="cuda") * 5 + i) % 16
        slots = dict.fromkeys(caches, live[: max(path) + 1])
        _commit_kv_torch(reference, slots, src, dst)
        assert graphs.try_replay(caches, slots, src, dst, (1, max(path)))
        snapshots.append((cache.clone(), a.clone(), other.clone(), b.clone()))
    for actual_a, expected_a, actual_b, expected_b in snapshots:
        assert torch.equal(actual_a, expected_a) and torch.equal(actual_b, expected_b)
    assert graphs.stats() == {"captured_rows": list(range(1, 8)), "replays": len(paths)}
    # A second stream must not overwrite the first stream's live graph inputs.
    with torch.cuda.stream(torch.cuda.Stream()):
        assert not graphs.try_replay(caches, slots, src, dst, (1, max(path)))


@requires_cuda
def test_kv_commit_graph_refuses_stale_bindings_or_unsupported_rows_before_writing():
    cache = _commit_cache("cuda")
    before = cache.clone()
    caches = {"a": cache, "alias": cache.detach()}
    graphs = TreeKVCommitGraphs.capture(caches, 7, 12, torch.cuda.Stream())
    assert graphs is not None
    live = torch.arange(12, device="cuda")
    slots = dict.fromkeys(caches, live)
    for n in (0, 8):
        rows = live[:n]
        assert not graphs.try_replay(caches, slots, rows, rows, (0, n - 1))
    src, dst = live[1:4], live[:3]
    bounds = (0, 3)
    assert not graphs.try_replay(
        caches, {**slots, "alias": live.flip((0,))}, src, dst, bounds
    )
    assert not graphs.try_replay(
        caches, dict.fromkeys(caches, live[:2]), src, dst, bounds
    )
    # Different strides with the same pointer, and new storage with the same shape.
    for replacement in (cache.as_strided(cache.shape, (24, 12, 3, 1)), cache.clone()):
        assert not graphs.try_replay(
            {**caches, "a": replacement}, slots, src, dst, bounds
        )
    cache.set_(before.clone())  # same Tensor object, different data pointer
    assert not graphs.try_replay(caches, slots, src, dst, bounds)
    assert torch.equal(cache, before) and torch.equal(caches["alias"], before)
    commit_kv_eager(caches, slots, src, dst)  # new and old storage now both move
    assert not torch.equal(caches["alias"], before)
    assert torch.equal(cache, caches["alias"])
    assert graphs.stats()["replays"] == 0
