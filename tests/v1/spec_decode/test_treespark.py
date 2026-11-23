# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dspark.cudagraph import TreeAttentionBuffers
from vllm.v1.worker.gpu.spec_decode.dspark.kv_commit import (
    TreeKVCommitGraphs,
    commit_kv_eager,
)
from vllm.v1.worker.gpu.spec_decode.dspark.tree import (
    DraftTree,
    draft_logits_to_target,
    expand_tree,
    verify_tree,
)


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


def _reserved_tree_input_batch(reserved: int):
    import numpy as np

    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    num_tokens = reserved + 1
    buffers = InputBuffers(1, num_tokens, torch.device("cpu"))
    batch = InputBatch.make_dummy(1, num_tokens, buffers, is_padding=False)
    return replace(
        batch,
        expanded_idx_mapping=torch.zeros(num_tokens, dtype=torch.int64),
        expanded_local_pos=torch.arange(num_tokens, dtype=torch.int32),
        positions=torch.arange(100, 100 + num_tokens),
        num_draft_tokens=reserved,
        num_draft_tokens_per_req=np.array([reserved], dtype=np.int32),
        logits_indices=torch.arange(num_tokens),
        cu_num_logits=batch.query_start_loc.clone(),
        cu_num_logits_np=batch.query_start_loc_np.copy(),
    )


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
    import numpy as np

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


def test_tree_attention_buffers_replace_tree_data_without_replacing_storage():
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch

    buffers = TreeAttentionBuffers(3, 3, torch.device("cpu"), max_num_tokens=8)
    positions = torch.arange(6)
    addresses = (
        buffers.visibility.data_ptr(),
        buffers.anchor_offsets.data_ptr(),
        buffers.positions.data_ptr(),
    )
    for num_reqs, width, offset, branched in (
        (3, 4, 0, False),
        (3, 4, 10, True),
        (1, 2, 20, False),
    ):
        visibility = torch.ones(num_reqs, width, width, dtype=torch.bool).tril()
        if branched:
            # Keep the shape but replace the chain by two sibling branches.
            visibility[:, 2, 1] = False
            visibility[:, 3, 2] = False
        offsets = torch.arange(num_reqs)
        tree_positions = torch.arange(6) + offset
        tree = TreeSparkBatch(
            trees={},
            anchor_offsets=offsets,
            visibility=visibility,
            positions=tree_positions,
            logit_depths=torch.zeros(6, dtype=torch.int32),
            draft_path_rows=torch.zeros(6, 3, dtype=torch.int64),
        )
        buffers.stage(tree, positions)
        expected_visibility = torch.zeros(3, 4, 4, dtype=torch.bool)
        expected_visibility[:num_reqs, :width, :width] = visibility
        expected_offsets = torch.full((3,), -1, dtype=torch.int64)
        expected_offsets[:num_reqs] = offsets
        torch.testing.assert_close(buffers.visibility, expected_visibility)
        torch.testing.assert_close(buffers.anchor_offsets, expected_offsets)
        torch.testing.assert_close(buffers.positions[:6], tree_positions)
        torch.testing.assert_close(positions, torch.arange(6))
        assert addresses == (
            buffers.visibility.data_ptr(),
            buffers.anchor_offsets.data_ptr(),
            buffers.positions.data_ptr(),
        )

    buffers.stage(None, positions)
    assert not buffers.visibility.any()
    assert (buffers.anchor_offsets == -1).all()
    torch.testing.assert_close(buffers.positions[:6], positions)


def test_tree_attention_positions_clear_padding_without_changing_draft_positions():
    buffers = TreeAttentionBuffers(1, 3, torch.device("cpu"), max_num_tokens=8)
    positions = torch.arange(8)
    buffers.stage(None, positions)
    buffers.stage(None, positions, num_actual_tokens=3)
    torch.testing.assert_close(
        buffers.positions, torch.tensor([0, 1, 2, 0, 0, 0, 0, 0])
    )
    torch.testing.assert_close(positions, torch.arange(8))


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
    assert path == [2, 4]
    assert output == [2, 4, 5]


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


def test_kv_commit_eager_snapshots_overlaps_and_moves_shared_storage_once():
    cache = _commit_cache("cpu")
    before = cache.clone()
    slots = torch.tensor([12, 9, 2, 7, 0, 15])
    # Swap logical rows 1 and 2 (cross-page) and copy another branch to row 3.
    # Copying row-by-row, or moving a second alias, would destroy the swap.
    src, dst = torch.tensor([2, 1, 5]), torch.tensor([1, 2, 3])
    commit_kv_eager(
        {"a": cache, "alias": cache.detach()}, {"a": slots, "alias": slots}, src, dst
    )
    expected = before.clone()
    for source, dest in [(2, 9), (9, 2), (15, 7)]:
        sb, so = divmod(source, 4)
        db, do = divmod(dest, 4)
        expected[db, :, do] = before[sb, :, so]
    assert torch.equal(cache, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="NVIDIA CUDA graph replay",
)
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
        commit_kv_eager(reference, slots, src, dst)
        assert graphs.try_replay(caches, slots, src, dst, (1, max(path)))
        snapshots.append((cache.clone(), a.clone(), other.clone(), b.clone()))
    for actual_a, expected_a, actual_b, expected_b in snapshots:
        assert torch.equal(actual_a, expected_a) and torch.equal(actual_b, expected_b)
    assert graphs.stats() == {"captured_rows": list(range(1, 8)), "replays": len(paths)}
    # A second stream must not overwrite the first stream's live graph inputs.
    with torch.cuda.stream(torch.cuda.Stream()):
        assert not graphs.try_replay(caches, slots, src, dst, (1, max(path)))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="NVIDIA CUDA graph replay",
)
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
