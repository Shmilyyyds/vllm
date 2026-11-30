# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration tests for FlexAttention backend vs default backend."""

import pytest
import torch
from packaging import version

from tests.utils import set_random_seed
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
)
from vllm.config import AttentionConfig
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backends.flex_attention import (
    BlockSparsityHint,
    FlexAttentionMetadataBuilder,
    physical_to_logical_mapping,
)

from ..models.utils import check_embeddings_close, check_logprobs_close

TORCH_VERSION = version.parse(torch.__version__)
MINIMUM_TORCH_VERSION = version.parse("2.7.0")
DIRECT_BUILD_VERSION = version.parse("2.9.dev0")


@pytest.mark.parametrize(
    ("supports_small_blocks", "uses_paged_kv", "expected"),
    [
        (True, True, (16, 16)),
        (True, False, (128, 128)),
        (False, True, (128, 128)),
        (False, False, (128, 128)),
    ],
)
def test_flex_attention_default_block_sizes(
    supports_small_blocks: bool,
    uses_paged_kv: bool,
    expected: tuple[int, int],
):
    block_sizes = FlexAttentionMetadataBuilder._get_block_sizes(
        AttentionConfig(),
        supports_small_blocks=supports_small_blocks,
        cache_block_size=16,
        uses_paged_kv=uses_paged_kv,
    )
    assert block_sizes == expected


def test_flex_attention_explicit_block_sizes_override_encoder_defaults():
    block_sizes = FlexAttentionMetadataBuilder._get_block_sizes(
        AttentionConfig(
            flex_attn_q_block_size=64,
            flex_attn_kv_block_size=32,
        ),
        supports_small_blocks=True,
        cache_block_size=16,
        uses_paged_kv=False,
    )
    assert block_sizes == (64, 32)


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < MINIMUM_TORCH_VERSION,
    reason="CUDA not available or PyTorch version < 2.7",
)
def test_flex_attention_full_cudagraphs(vllm_runner):
    """Test the numerics for flex attention full cudagraphs support."""
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    seed = 42
    max_tokens = 24
    num_logprobs = 5
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
    ]

    # Run with flex attention eager
    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_flex:
        output_eager = llm_flex.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    # Run with flex attention compiled
    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=False,
        gpu_memory_utilization=0.85,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_default:
        output_compile = llm_default.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=output_eager,
        outputs_1_lst=output_compile,
        name_0="eager",
        name_1="compile",
    )


def windowed_causal_mask_mod(b, h, q_idx, kv_idx):
    return (kv_idx <= q_idx) & (q_idx - kv_idx < 4)


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < MINIMUM_TORCH_VERSION,
    reason="CUDA not available or PyTorch version < 2.7",
)
def test_flex_attention_custom_mask_full_cudagraphs(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(
        Attention,
        "logical_mask_mod",
        staticmethod(windowed_causal_mask_mod),
        raising=False,
    )

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    seed = 42
    max_tokens = 24
    num_logprobs = 5
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
    ]

    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_eager:
        output_eager = llm_eager.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=False,
        gpu_memory_utilization=0.85,
        compilation_config={
            "cudagraph_mode": "FULL",
            "cudagraph_capture_sizes": [4],
        },
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_cudagraph:
        output_cudagraph = llm_cudagraph.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=output_eager,
        outputs_1_lst=output_cudagraph,
        name_0="eager",
        name_1="cudagraph",
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < MINIMUM_TORCH_VERSION,
    reason="CUDA not available or PyTorch version < 2.7",
)
def test_flex_attention_vs_default_backend(vllm_runner):
    """Test that FlexAttention produces the same outputs as the default backend.

    This test compares the outputs from the FlexAttention backend with
    the default backend, ensuring they are similar when using the same seed.
    """
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    seed = 42
    max_tokens = 24
    num_logprobs = 5
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
    ]

    # Run with flex attention
    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_flex:
        output_flex = llm_flex.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    # Run with default backend
    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    ) as llm_default:
        output_default = llm_default.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=output_flex,
        outputs_1_lst=output_default,
        name_0="flex",
        name_1="default",
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < MINIMUM_TORCH_VERSION,
    reason="CUDA not available or PyTorch version < 2.7",
)
def test_encoder_flex_attention_vs_default_backend(vllm_runner):
    """Test that FlexAttention produces the same outputs as the default backend.

    This test compares the outputs from the FlexAttention backend with
    the default backend for encoder models.
    """
    model_name = "BAAI/bge-base-en-v1.5"
    # Exercise packed sequence boundaries inside 128-token FlexAttention
    # blocks, including sequences that span more than one block.
    prompts = [
        "hello " * 120,
        "world " * 130,
        "attention " * 254,
    ]

    # Run with flex attention
    with vllm_runner(
        model_name,
        runner="pooling",
        dtype=torch.bfloat16,
        tensor_parallel_size=1,
        max_model_len=384,
        enforce_eager=True,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_flex:
        flex_outputs = llm_flex.embed(prompts)

    # Run with default backend
    with vllm_runner(
        model_name,
        runner="pooling",
        dtype=torch.bfloat16,
        tensor_parallel_size=1,
        max_model_len=384,
        enforce_eager=True,
    ) as llm_default:
        default_outputs = llm_default.embed(prompts)

    check_embeddings_close(
        embeddings_0_lst=flex_outputs,
        embeddings_1_lst=default_outputs,
        name_0="flex",
        name_1="default",
        tol=1e-2,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < DIRECT_BUILD_VERSION,
    reason="CUDA not available or PyTorch version < 2.7",
)
def test_block_mask_direct_vs_slow_path():
    """Test that direct path block mask is a superset of slow path.

    The direct path may include extra blocks for performance (over-estimation),
    but must include all blocks that the slow path determines are necessary.
    """
    device = torch.device("cuda")

    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen2.5-1.5B-Instruct", block_size=16, max_model_len=1024
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)

    # Use a mixed batch that will create groups spanning multiple sequences
    batch_spec = BatchSpec(
        seq_lens=[35, 64, 128, 256], query_lens=[33, 5, 32, 64], name="test_mixed_batch"
    )

    common_attn_metadata = create_common_attn_metadata(
        batch_spec, vllm_config.cache_config.block_size, device
    )

    builder = FlexAttentionMetadataBuilder(kv_cache_spec, [], vllm_config, device)

    metadata_direct = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )
    builder.direct_build = False
    metadata_slow = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )

    assert metadata_direct.block_mask is not None
    assert metadata_slow.block_mask is not None

    # Extract block indices for comparison, B, H are the same
    direct_indices = metadata_direct.block_mask.kv_indices[0, 0]
    slow_indices = metadata_slow.block_mask.kv_indices[0, 0]
    direct_num = metadata_direct.block_mask.kv_num_blocks[0, 0]
    slow_num = metadata_slow.block_mask.kv_num_blocks[0, 0]

    # main test: every block needed by slow path must be in direct path
    num_groups = direct_num.shape[0]
    all_contained = True
    missing_details = []

    for group_idx in range(num_groups):
        direct_blocks = set(direct_indices[group_idx, : direct_num[group_idx]].tolist())
        slow_blocks = set(slow_indices[group_idx, : slow_num[group_idx]].tolist())

        missing_blocks = slow_blocks - direct_blocks
        if missing_blocks:
            all_contained = False
            missing_details.append(
                f"Group {group_idx}: missing {sorted(missing_blocks)}"
            )

    assert all_contained, (
        "Direct path is missing blocks required by slow path:\n"
        + "\n".join(missing_details)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < DIRECT_BUILD_VERSION,
    reason="CUDA not available or PyTorch version < 2.9",
)
@pytest.mark.parametrize("direct_build", [True, False])
@torch.inference_mode()
def test_flex_attention_request_count_changes_reuse_compiled_graph(direct_build):
    """Request-count changes preserve attention results and compiled graph reuse."""
    from torch._dynamo.testing import CompileCounterWithBackend
    from torch.nn.attention.flex_attention import flex_attention

    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends.flex_attention import get_kernel_options

    torch.manual_seed(42)
    device = torch.device("cuda")
    config = create_vllm_config(
        model_name="Qwen/Qwen3-0.6B",
        max_model_len=128,
        num_gpu_blocks=40,
        max_num_seqs=8,
        max_num_batched_tokens=128,
    )
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    config.attention_config.flex_attn_kv_block_size = 16 if direct_build else 32
    builder = FlexAttentionMetadataBuilder(
        create_standard_kv_cache_spec(config), [], config, device
    )
    assert builder.direct_build == direct_build
    query = torch.randn(1, 2, 32, 64, device=device)
    key = torch.randn(1, 2, 640, 64, device=device)
    value = torch.randn_like(key)
    kernel_options = get_kernel_options(query, 16, builder.kv_block_size, direct_build)
    counter = CompileCounterWithBackend("inductor")
    compiled_attention = torch.compile(flex_attention, backend=counter, fullgraph=True)

    def build_metadata(num_reqs):
        # Keep Q/K tensor and block-mask sizes fixed to isolate request counts.
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[64] * num_reqs, query_lens=[32 // num_reqs] * num_reqs),
            16,
            device,
            max_block_idx=40,
        )
        common.block_table_tensor.copy_(
            torch.arange(1, num_reqs * 4 + 1, device=device).view(num_reqs, 4)
        )
        return builder.build(0, common)

    def attend(metadata):
        return compiled_attention(
            query,
            key,
            value,
            block_mask=metadata.block_mask,
            kernel_options=kernel_options,
        )

    def reference(num_reqs):
        query_len = 32 // num_reqs
        q_idx = torch.arange(32, device=device)[:, None]
        kv_idx = torch.arange(640, device=device)[None, :]
        request = q_idx // query_len
        logical_q = q_idx % query_len + 64 - query_len
        logical_kv = kv_idx - (request * 4 + 1) * 16
        mask = (logical_kv >= 0) & (logical_kv <= logical_q)
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )

    for num_reqs in (4, 2, 1, 8, 1):
        metadata = build_metadata(num_reqs)
        torch.testing.assert_close(
            attend(metadata), reference(num_reqs), atol=1e-4, rtol=1e-4
        )
    assert counter.frame_count == 1

    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = attend(metadata)
    for num_reqs in (8, 2, 1):
        metadata = build_metadata(num_reqs)
        graph.replay()
        torch.testing.assert_close(output, reference(num_reqs), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < DIRECT_BUILD_VERSION,
    reason="CUDA and PyTorch >= 2.9 are required for these FlexAttention graphs",
)
@pytest.mark.parametrize("attention_kind", ["tree", "causal", "noncausal"])
@pytest.mark.parametrize("direct_build", [True, False])
@torch.inference_mode()
def test_flex_full_graph_replay_refreshes_context_and_tree_mask(
    attention_kind, direct_build
):
    """A captured mask follows new pages, tree edges, and padded query rows."""
    from torch.nn.attention.flex_attention import flex_attention

    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends.flex_attention import (
        FlexAttentionBackend,
        get_kernel_options,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
        _prepare_dflash_inputs_to_capture,
    )
    from vllm.v1.worker.gpu.spec_decode.dspark.cudagraph import TreeAttentionBuffers
    from vllm.v1.worker.gpu.spec_decode.dspark.tree import DraftTree
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch
    from vllm.v1.worker.utils import AttentionGroup

    torch.manual_seed(42)
    device = torch.device("cuda")
    config = create_vllm_config(
        max_model_len=64,
        num_gpu_blocks=8,
        max_num_seqs=1,
        max_num_batched_tokens=16,
    )
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    config.attention_config.flex_attn_kv_block_size = 16 if direct_build else 32
    spec = create_standard_kv_cache_spec(config)
    group = AttentionGroup(FlexAttentionBackend, ["attention"], spec, 0)
    group.create_metadata_builders(config, device)
    builder = group.get_metadata_builder()
    assert builder.direct_build == direct_build
    tree_inputs = TreeAttentionBuffers(1, 3, device, max_num_tokens=16)
    is_tree = attention_kind == "tree"
    causal = attention_kind != "noncausal"
    if is_tree:
        tree_inputs.bind([[group]], {"attention"})
    kv_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["attention"], spec)],
    )
    # Exercise the real draft capture metadata path, including its CPU lengths.
    capture_state = _prepare_dflash_inputs_to_capture(
        num_reqs=1,
        num_tokens=4,
        input_buffers=InputBuffers(1, 16, device),
        block_tables=BlockTables([16], 1, 16, [4], device),
        attn_groups=[[group]],
        kv_cache_config=kv_config,
        max_model_len=64,
        skip_attn=False,
        causal=causal,
    )
    assert capture_state.attn_metadata is not None
    captured_metadata = capture_state.attn_metadata["attention"]
    query = torch.zeros(1, 1, 4, 64, device=device)
    key = torch.zeros(1, 1, 128, 64, device=device)
    value = torch.randn_like(key)
    compiled_attention = torch.compile(flex_attention, fullgraph=True)
    kernel_options = get_kernel_options(query, 16, builder.kv_block_size, direct_build)

    def attend():
        return compiled_attention(
            query,
            key,
            value,
            block_mask=captured_metadata.block_mask,
            kernel_options=kernel_options,
        )

    attend()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = attend()

    pages = torch.tensor([5, 2, 7, 3], dtype=torch.int32, device=device)
    chain = DraftTree([1, 2, 3], [0, 1, 2], [1, 2, 3])
    branches = DraftTree([1, 2, 3], [0, 0, 1], [1, 1, 2])
    reparented = DraftTree([1, 2, 3], [0, 0, 2], [1, 1, 2])
    for seq_len, num_queries, proposal in (
        (4, 4, None),
        (20, 4, chain),
        (36, 4, branches),
        (36, 4, reparented),
        (52, 4, branches),
        (36, 3, reparented),
        (20, 2, branches),
        (4, 4, None),
    ):
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[seq_len], query_lens=[num_queries]),
            16,
            device,
            max_block_idx=8,
        )
        # FULL graphs execute all four rows, including an empty padded suffix.
        common.num_actual_tokens = 4
        common.causal = causal
        common.block_table_tensor.copy_(pages[: (seq_len + 15) // 16][None])
        prefix_len = seq_len - num_queries
        positions = torch.arange(4, device=device) + prefix_len
        tree = None
        if is_tree and proposal is not None:
            count = num_queries - 1
            tree = TreeSparkBatch(
                trees={0: proposal},
                req_meta=[(0, 0, count, count)],
                base_positions=positions,
                cu_logits=[0, num_queries],
                num_logits=num_queries,
                max_depth=3,
                width=count + 1,
            )
        tree_inputs.stage(tree, positions, num_actual_tokens=num_queries)
        builder.build(0, common)
        graph.replay()

        logical_k = torch.arange(seq_len, device=device)
        physical_k = pages[logical_k // 16].long() * 16 + logical_k % 16
        visible = torch.ones(num_queries, seq_len, dtype=torch.bool, device=device)
        if causal:
            logical_q = prefix_len + torch.arange(num_queries, device=device)
            visible = logical_k[None] <= logical_q[:, None]
        if is_tree and proposal is not None:
            visible[:, prefix_len:] = torch.tensor(
                proposal.attention_mask(num_queries - 1), device=device
            )
        mask = torch.zeros(4, 128, dtype=torch.bool, device=device)
        mask[:num_queries, physical_k] = visible

        def reference(mask=mask):
            return torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=mask
            )

        torch.testing.assert_close(output, reference(), atol=1e-4, rtol=1e-4)
        if is_tree and seq_len == 36 and proposal is branches:
            # Changing a sibling's value must leave the other branch unchanged.
            previous = output.clone()
            value[:, :, physical_k[prefix_len + 2]].add_(32)
            graph.replay()
            torch.testing.assert_close(
                output[:, :, :2], previous[:, :, :2], atol=0, rtol=0
            )
            assert not torch.equal(output[:, :, 2], previous[:, :, 2])
            torch.testing.assert_close(output, reference(), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < DIRECT_BUILD_VERSION,
    reason="CUDA and PyTorch >= 2.9 are required for these FlexAttention graphs",
)
@torch.inference_mode()
def test_flex_generic_full_graph_refreshes_partial_and_full_block_lists():
    """Replay follows blocks moving between partial, full, and unused lists."""
    from torch.nn.attention.flex_attention import flex_attention

    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends.flex_attention import get_kernel_options

    torch.manual_seed(42)
    device = torch.device("cuda")
    config = create_vllm_config(
        max_model_len=64,
        num_gpu_blocks=8,
        max_num_seqs=1,
        max_num_batched_tokens=16,
    )
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    # A kernel KV block covers two cache pages, which selects the generic path.
    config.attention_config.flex_attn_kv_block_size = 32
    builder = FlexAttentionMetadataBuilder(
        create_standard_kv_cache_spec(config), [], config, device
    )
    assert not builder.direct_build
    query = torch.zeros(1, 1, 16, 64, device=device)
    key = torch.zeros(1, 1, 128, 64, device=device)
    value = torch.randn_like(key)
    compiled_attention = torch.compile(flex_attention, fullgraph=True)
    kernel_options = get_kernel_options(query, 16, 32, False)

    def build(seq_len, page_ids):
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[seq_len], query_lens=[16]),
            16,
            device,
            max_block_idx=8,
        )
        common.block_table_tensor.copy_(page_ids[: (seq_len + 15) // 16][None])
        return builder.build(0, common)

    pages = torch.tensor([4, 5, 2, 3], dtype=torch.int32, device=device)
    metadata = build(16, pages)

    def attend():
        return compiled_attention(
            query,
            key,
            value,
            block_mask=metadata.block_mask,
            kernel_options=kernel_options,
        )

    attend()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = attend()

    for seq_len, page_ids, has_full_block in (
        (64, [4, 5, 2, 3], True),
        (32, [4, 5, 2, 3], False),
        (64, [2, 3, 6, 7], True),
        (16, [6, 7, 2, 3], False),
    ):
        pages.copy_(torch.tensor(page_ids, dtype=torch.int32, device=device))
        updated = build(seq_len, pages)
        assert updated.block_mask is not None
        assert updated.block_mask.full_kv_num_blocks is not None
        assert bool(updated.block_mask.full_kv_num_blocks.any()) == has_full_block
        graph.replay()

        logical_k = torch.arange(seq_len, device=device)
        physical_k = pages[logical_k // 16].long() * 16 + logical_k % 16
        logical_q = seq_len - 16 + torch.arange(16, device=device)
        mask = torch.zeros(16, 128, dtype=torch.bool, device=device)
        mask[:, physical_k] = logical_k[None] <= logical_q[:, None]
        reference = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )
        torch.testing.assert_close(output, reference, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or TORCH_VERSION < DIRECT_BUILD_VERSION,
    reason="Fused direct metadata requires NVIDIA CUDA and PyTorch >= 2.9",
)
@pytest.mark.parametrize("full_graph", [False, True])
@torch.inference_mode()
def test_flex_fused_direct_metadata_matches_reference(monkeypatch, full_graph):
    """Reuse the same storage across aligned, mixed, padded and shrinking batches."""
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends import flex_attention as flex

    torch.manual_seed(42)
    device = torch.device("cuda")
    config = create_vllm_config(
        max_model_len=1600,
        num_gpu_blocks=128,
        max_num_seqs=2,
        max_num_batched_tokens=512,
    )
    config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL if full_graph else CUDAGraphMode.NONE
    )
    spec = create_standard_kv_cache_spec(config)
    builder = FlexAttentionMetadataBuilder(spec, [], config, device)
    reference = FlexAttentionMetadataBuilder(spec, [], config, device)
    addresses = None

    cases = [([80], [q], q) for q in (14, 16, 21, 25)]
    if full_graph:
        cases.append(([80], [14], 32))
    cases.extend(
        [
            ([512], [512], 512),
            ([80, 48], [16, 16], 32),
            ([80], [80], 80),  # The last alias of page 3 is still in the future.
            ([1600], [64], 64),  # 100 blocks, 4 groups.
            ([80], [14], 14),  # 5 blocks, 1 group.
            ([80, 64], [5, 5], 10),  # Old direct path writes to the same buffers.
            ([320], [48], 48),  # 20 blocks, 3 groups, including previously idle rows.
        ]
    )
    for step, (lengths, queries, padded) in enumerate(cases):
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=lengths, query_lens=queries),
            16,
            device,
            max_block_idx=128,
            arange_block_indices=True,
        )
        common.num_actual_tokens = padded
        table = common.block_table_tensor
        table.add_(step + 1).remainder_(127).add_(1)
        if queries == [80]:
            table[0] = table.new_tensor([3, 0, 5, 3, 7])
        if lengths == [1600]:
            # Repeat a page both within a 32-lane tile and across tiles.
            table[0, 29:34] = 126
        # Disable only Triton metadata, not direct_build (that selects a
        # different, generic algorithm). Both builders use real CUDA tensors.
        with monkeypatch.context() as m:
            m.setattr(flex, "HAS_TRITON", False)
            ref = reference.build(0, common)
        out = builder.build(0, common)
        fused = queries != [5, 5]
        assert ref.direct_build and out.direct_build
        assert (out.num_blocks_per_seq is None) == fused
        n = len(lengths)
        assert torch.equal(out.query_start_loc[: n + 1], ref.query_start_loc[: n + 1])
        for field in ("seq_lens", "decode_offset", "physical_to_logical"):
            assert torch.equal(getattr(out, field)[:n], getattr(ref, field)[:n])
        assert torch.equal(out.doc_ids, ref.doc_ids)
        mask, expected = out.block_mask, ref.block_mask
        assert mask is not None and expected is not None
        assert torch.equal(mask.kv_num_blocks, expected.kv_num_blocks)
        for g, count in enumerate(mask.kv_num_blocks.flatten().tolist()):
            actual = mask.kv_indices[0, 0, g]
            assert torch.equal(actual[:count], expected.kv_indices[0, 0, g, :count])
            if fused:
                assert (out.persistent_kv_indices[g, count:] == -1).all()
        pointers = tuple(
            buf.data_ptr()
            for buf in (
                out.query_start_loc,
                out.seq_lens,
                out.decode_offset,
                out.doc_ids,
                out.physical_to_logical,
                mask.kv_num_blocks,
                mask.kv_indices,
            )
        )
        if addresses is None:
            addresses = pointers
        assert pointers == addresses
        if full_graph:
            assert mask.kv_indices.shape == expected.kv_indices.shape
        if full_graph and (queries == [80] or padded > sum(queries)):
            q = torch.randn(1, 1, padded, 64, device=device)
            k = torch.randn(1, 1, out.total_cache_tokens, 64, device=device)
            v = torch.randn_like(k)
            opts = flex.get_kernel_options(q, 16, 16, True)
            actual = flex.flex_attention_compiled(
                q, k, v, block_mask=mask, kernel_options=opts
            )
            baseline = flex.flex_attention_compiled(
                q, k, v, block_mask=expected, kernel_options=opts
            )
            torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
            assert not actual[:, :, sum(queries) :].count_nonzero()

    # Invalid physical pages and a narrower-than-advertised table are not
    # valid inputs to the scatter-based reference; check the safe result directly.
    common = create_common_attn_metadata(BatchSpec([80], [16]), 16, device)
    backing = torch.tensor(
        [[3, 9, -1, 9, 128, 9, 7, 9]], device=device, dtype=torch.int32
    )
    common.block_table_tensor = backing[:, ::2]
    out = builder.build(0, common)
    assert out.num_blocks_per_seq is None
    assert out.block_mask.kv_num_blocks.item() == 2
    assert out.block_mask.kv_indices[0, 0, 0, :2].tolist() == [3, 7]
    live = (out.physical_to_logical[0] >= 0).nonzero().flatten()
    assert live.tolist() == [3, 7]
    assert out.physical_to_logical[0, live].tolist() == [0, 3]
    if full_graph:
        empty = create_common_attn_metadata(BatchSpec([0], [0]), 16, device)
        empty.num_actual_tokens = 16
        out = builder.build(0, empty)
        assert out.num_blocks_per_seq is None
        assert not out.block_mask.kv_num_blocks.count_nonzero()
        assert (out.block_mask.kv_indices == -1).all()
        assert (out.physical_to_logical[0] == -1).all()
        assert not out.doc_ids.count_nonzero()


def test_physical_to_logical_mapping_handles_reused_blocks():
    """Regression test: reused physical blocks map to the latest logical block.

    For sliding-window / hybrid attention layers, physical KV-cache blocks can be
    reused over time. The inverse mapping must therefore select the latest
    logical block index for a physical block id.
    """
    # Padding should not make physical block 0 look live.
    block_table = torch.tensor([[6, 0, 0, 0]], dtype=torch.int32)
    seq_lens = torch.tensor([1 * 16], dtype=torch.int32)  # only 1 block valid
    out = physical_to_logical_mapping(
        block_table=block_table, seq_lens=seq_lens, block_size=16, total_blocks=10
    )
    assert out[0, 0].item() == -1
    assert out[0, 6].item() == 0

    # If a physical block id appears multiple times (block reuse), mapping should
    # point to the latest logical block index.
    block_table2 = torch.tensor([[2, 2, 5]], dtype=torch.int32)
    seq_lens2 = torch.tensor([3 * 16], dtype=torch.int32)
    out2 = physical_to_logical_mapping(
        block_table=block_table2, seq_lens=seq_lens2, block_size=16, total_blocks=8
    )
    assert out2[0, 2].item() == 1


@pytest.mark.skipif(
    not torch.cuda.is_available() or TORCH_VERSION < DIRECT_BUILD_VERSION,
    reason="CUDA not available or PyTorch version < 2.9",
)
def test_block_sparsity_hint_prunes_blocks():
    """Test that BlockSparsityHint prunes KV blocks from the direct build path.

    Uses a hint that only keeps the diagonal (q_block == kv_block) to verify
    that off-diagonal blocks are excluded from the resulting BlockMask.
    """
    device = torch.device("cuda")

    vllm_config = create_vllm_config(
        model_name="facebook/opt-125m",
        block_size=16,
        max_model_len=1024,
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)

    batch_spec = BatchSpec(
        seq_lens=[256],
        query_lens=[256],
        name="test_sparsity_hint",
    )

    common_attn_metadata = create_common_attn_metadata(
        batch_spec, vllm_config.cache_config.block_size, device
    )

    builder = FlexAttentionMetadataBuilder(kv_cache_spec, [], vllm_config, device)

    metadata_no_hint = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )
    metadata_no_hint.block_mask = metadata_no_hint._build_block_mask_direct()
    assert metadata_no_hint.block_mask.kv_num_blocks.max().item() > 1

    def diagonal_hint(q_block_idx, kv_block_idx, block_size):
        return q_block_idx == kv_block_idx

    metadata_with_hint = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )
    metadata_with_hint.block_sparsity_hint = BlockSparsityHint(
        hint_fn=diagonal_hint,
    )
    metadata_with_hint.block_mask = metadata_with_hint._build_block_mask_direct()
    assert metadata_with_hint.block_mask.kv_num_blocks.max().item() <= 1


if __name__ == "__main__":
    pytest.main([__file__])
