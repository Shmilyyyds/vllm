# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import math
import re
import runpy
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k_offline
from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.platforms import current_platform
from vllm.sampling_params import StructuredOutputsParams

from ...utils import (
    compute_acceptance_len,
    compute_acceptance_rate,
    get_spec_decode_metric_value,
)

REGRESSION_TOLERANCE = 0.95


@dataclass(frozen=True)
class DSparkCorrectnessConfig:
    model: str
    draft_model: str
    reference_accuracy: float
    reference_acceptance_rate: float
    reference_acceptance_len: float
    num_speculative_tokens: int = 7
    max_model_len: int = 4096
    max_num_seqs: int | None = None
    num_questions: int = 1319
    max_tokens: int = 256
    use_chat_completions: bool = False
    chat_template_kwargs: dict[str, object] | None = None
    attention_backend: str | None = None
    gpu_memory_utilization: float = 0.92
    enforce_eager: bool = False
    disable_flashinfer_sampler: bool = False
    language_model_only: bool = False


def test_treespark_benchmark_compile_short_context(vllm_runner, monkeypatch):
    """Short-context benchmark warmup must start and preserve eager logprobs."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    benchmark = (
        Path(__file__).resolve().parents[6] / "benchmarks/benchmark_treespark.py"
    )
    engine_options = runpy.run_path(str(benchmark))["engine_options"]
    args = argparse.Namespace(
        target="Qwen/Qwen3-4B",
        draft="deepseek-ai/dspark_qwen3_4b_block7",
        batch_size=1,
        worker="adapt0.05",
        execution="eager",
        async_scheduling=False,
        generic_attention=False,
        draft_sample_method=None,
        draft_topk=None,
        gpu_tree_expand=False,  # Use the original host heap as the eager reference.
        beam_width=8,
        commit_kv_cudagraph=False,
        profile=None,
    )
    prompts = ["The first five positive even numbers are"]
    options = engine_options(args, max_model_len=384)
    with vllm_runner(options.pop("model"), **options) as baseline:
        expected = baseline.generate_greedy_logprobs(prompts, 4, 5)

    args.execution = "compile"
    args.gpu_tree_expand = True
    options = engine_options(args, max_model_len=384)
    with vllm_runner(options.pop("model"), **options) as runner:
        actual = runner.generate_greedy_logprobs(prompts, 4, 5)

    check_logprobs_close(
        outputs_0_lst=expected,
        outputs_1_lst=actual,
        name_0="TreeSpark benchmark eager",
        name_1="TreeSpark benchmark compile",
        always_check_logprobs=True,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA FlexAttention"
)
@pytest.mark.parametrize(
    (
        "execution",
        "draft_sample_method",
        "draft_topk",
        "async_scheduling",
        "generic",
        "tree_theta",
    ),
    [
        ("eager", "greedy", None, False, False, 0.0),
        ("compile", "greedy", None, False, False, 0.0),
        ("piecewise", "greedy", None, False, False, 0.0),
        ("full", "greedy", None, False, False, 0.0),
        ("eager", "probabilistic", 32, False, False, 0.0),
        ("full", "greedy", 32, False, False, 0.0),
        ("full", "probabilistic", None, False, False, 0.0),
        ("full", "probabilistic", 32, False, False, 0.0),
        ("full", "greedy", None, False, True, 0.0),
        ("eager", "greedy", None, True, False, 0.0),
        ("full", "probabilistic", 32, True, False, 0.0),
        ("full", "greedy", None, True, True, 0.0),
        ("full", "probabilistic", 1, True, False, 0.0),
        ("eager", "greedy", None, True, False, 1.0),
        ("full", "greedy", None, True, False, 1.0),
    ],
)
def test_treespark_matches_target_for_point_mass_sampling(
    vllm_runner,
    execution,
    draft_sample_method,
    draft_topk,
    async_scheduling,
    generic,
    tree_theta,
):
    """Tree inputs and draft outputs must refresh across compiled/graph calls."""
    prompts = [
        "The first five positive even numbers are",
        "The capital city of France is",
    ]
    options = dict(
        enforce_eager=True,
        async_scheduling=async_scheduling,
        attention_config={"backend": "FLEX_ATTENTION"},
        max_model_len=512,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        disable_log_stats=False,
    )
    if generic:
        options["block_size"] = 16
        options["attention_config"]["flex_attn_kv_block_size"] = 32
    with vllm_runner("Qwen/Qwen3-4B", **options) as baseline:
        expected = baseline.generate_greedy_logprobs(prompts, 24, 5)
        expected_next_request = baseline.generate_greedy_logprobs(prompts[1:], 17, 5)
        expected_last_token = baseline.generate_greedy_logprobs(prompts[:1], 1, 5)
    if execution != "eager":
        options["enforce_eager"] = False
        options["compilation_config"] = CompilationConfig(
            mode="VLLM_COMPILE",
            cudagraph_mode={
                "compile": "NONE",
                "piecewise": "PIECEWISE",
                "full": "FULL_AND_PIECEWISE",
            }[execution],
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64],
        )
    with vllm_runner(
        "Qwen/Qwen3-4B",
        speculative_config={
            "method": "dspark",
            "model": "deepseek-ai/dspark_qwen3_4b_block7",
            "num_speculative_tokens": 7,
            "draft_sample_method": draft_sample_method,
            "dspark_draft_topk": draft_topk,
            "treespark": {"max_nodes": 16, "max_children": 3, "theta": tree_theta},
            **({"attention_backend": "FLEX_ATTENTION"} if generic else {}),
        },
        **options,
    ) as model:
        assert (
            model.get_llm().llm_engine.vllm_config.scheduler_config.async_scheduling
            is async_scheduling
        )
        actual = model.generate_greedy_logprobs(prompts, 24, 5)
        metrics = model.get_llm().get_metrics()
        rounds = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
        nodes = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_draft_tokens"
        )
        assert rounds > 0
        if tree_theta == 1:
            assert nodes == 0
        elif draft_topk == 1:
            assert 0 < nodes <= 7 * rounds
        else:
            assert nodes > 7 * rounds
        # At nonzero temperature, top-k=1 still makes the target a point
        # mass. The stochastic tree verifier must preserve that distribution.
        stochastic = model.generate_w_logprobs(
            prompts,
            SamplingParams(
                temperature=0.8, top_k=1, max_tokens=24, logprobs=5, seed=17
            ),
        )
        # Reuse request slots with a smaller batch after both sampling paths.
        # A captured tensor must not retain a previous request's tree or logits.
        actual_next_request = model.generate_greedy_logprobs(prompts[1:], 17, 5)
        actual_last_token = model.generate_greedy_logprobs(prompts[:1], 1, 5)

    check_logprobs_close(
        outputs_0_lst=expected,
        outputs_1_lst=actual,
        name_0="target-only",
        name_1="TreeSpark",
        always_check_logprobs=True,
    )
    check_logprobs_close(
        outputs_0_lst=expected,
        outputs_1_lst=stochastic,
        name_0="target-only",
        name_1="TreeSpark stochastic",
    )
    check_logprobs_close(
        outputs_0_lst=expected_next_request,
        outputs_1_lst=actual_next_request,
        name_0="target-only next request",
        name_1=f"TreeSpark {execution} next request",
        always_check_logprobs=True,
    )
    check_logprobs_close(
        outputs_0_lst=expected_last_token,
        outputs_1_lst=actual_last_token,
        name_0="target-only output cap",
        name_1=f"TreeSpark {execution} output cap",
        always_check_logprobs=True,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA FlexAttention"
)
@pytest.mark.parametrize("execution", ["eager", "full"])
def test_treespark_async_mixed_grammar_and_output_caps(vllm_runner, execution):
    """Grammar rows stay target-only while neighboring requests verify trees."""
    options = dict(
        async_scheduling=True,
        enforce_eager=execution == "eager",
        attention_config={"backend": "FLEX_ATTENTION"},
        max_model_len=512,
        max_num_seqs=3,
        max_num_batched_tokens=128,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )
    if execution == "full":
        options["compilation_config"] = CompilationConfig(
            mode="VLLM_COMPILE",
            cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64],
        )
    pattern = r'\{"city": "(Paris|Berlin|Madrid)"\}'
    constrained = SamplingParams(
        temperature=0,
        max_tokens=32,
        structured_outputs=StructuredOutputsParams(regex=pattern),
    )
    with vllm_runner(
        "Qwen/Qwen3-4B",
        speculative_config={
            "method": "dspark",
            "model": "deepseek-ai/dspark_qwen3_4b_block7",
            "num_speculative_tokens": 7,
            "treespark": {"max_nodes": 16, "max_children": 3, "theta": 0.0},
        },
        **options,
    ) as runner:
        llm = runner.get_llm()
        assert llm.llm_engine.vllm_config.scheduler_config.async_scheduling
        grammar_prompt = "Return a JSON object naming a European capital."
        grammar_only = llm.generate(grammar_prompt, constrained, use_tqdm=False)
        assert re.fullmatch(pattern, grammar_only[0].outputs[0].text)
        assert (
            get_spec_decode_metric_value(
                llm.get_metrics(), "vllm:spec_decode_num_draft_tokens"
            )
            == 0
        )
        outputs = llm.generate(
            [grammar_prompt, "The first five positive even numbers are", "Hello"],
            [
                constrained,
                SamplingParams(temperature=0, max_tokens=24, ignore_eos=True),
                SamplingParams(temperature=0, max_tokens=1, ignore_eos=True),
            ],
            use_tqdm=False,
        )
        assert len(outputs) == 3
        assert re.fullmatch(pattern, outputs[0].outputs[0].text)
        assert len(outputs[1].outputs[0].token_ids) == 24
        assert len(outputs[2].outputs[0].token_ids) == 1
        metrics = llm.get_metrics()
        rounds = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
        nodes = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_draft_tokens"
        )
        accepted = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_accepted_tokens"
        )
        assert rounds > 0 and nodes > 7 * rounds
        assert 0 < accepted <= nodes


# References from 12 full GSM8K runs at temperature 1.0: accuracy 0.782-0.814,
# acceptance rate 0.418-0.434, acceptance length 3.928-4.037.
QWEN3_DSPARK_DEEPSPEC = DSparkCorrectnessConfig(
    model="Qwen/Qwen3-4B-FP8",
    draft_model="deepseek-ai/dspark_qwen3_4b_block7",
    reference_accuracy=0.801,
    reference_acceptance_rate=0.428,
    reference_acceptance_len=3.994,
    attention_backend="FLASH_ATTN",
)

# References from five 200-question runs at temperature 1.0: accuracy
# 0.900-0.955, acceptance rate 0.578-0.595, acceptance length 5.044-5.167.
GEMMA4_DSPARK_DEEPSPEC = DSparkCorrectnessConfig(
    model="RedHatAI/gemma-4-12B-it-NVFP4",
    draft_model="deepseek-ai/dspark_gemma4_12b_block7",
    reference_accuracy=0.92,
    reference_acceptance_rate=0.58,
    reference_acceptance_len=5.0,
    max_num_seqs=32,
    num_questions=200,
    use_chat_completions=True,
    gpu_memory_utilization=0.85,
    enforce_eager=True,
    disable_flashinfer_sampler=True,
    language_model_only=True,
)

# Reference from 200 GSM8K questions at temperature 1.0.
QWEN3_6_DSPARK_SPECULATORS = DSparkCorrectnessConfig(
    model="RedHatAI/Qwen3.6-35B-A3B-NVFP4",
    draft_model="RedHatAI/Qwen3.6-35B-A3B-speculator.dspark",
    reference_accuracy=0.85,
    reference_acceptance_rate=0.41,
    reference_acceptance_len=4.25,
    num_speculative_tokens=8,
    max_num_seqs=32,
    num_questions=200,
    use_chat_completions=True,
    chat_template_kwargs={"enable_thinking": False},
    gpu_memory_utilization=0.85,
    language_model_only=True,
)


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(QWEN3_DSPARK_DEEPSPEC, id="qwen3-deepspec"),
        pytest.param(GEMMA4_DSPARK_DEEPSPEC, id="gemma4-deepspec"),
        pytest.param(QWEN3_6_DSPARK_SPECULATORS, id="qwen3.6-speculators"),
    ],
)
def test_dspark_correctness_and_acceptance_rate(
    monkeypatch: pytest.MonkeyPatch,
    config: DSparkCorrectnessConfig,
    vllm_runner,
):
    """Guard GSM8K accuracy and acceptance metrics for DSpark models."""
    if config.disable_flashinfer_sampler:
        monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")

    speculative_config = {
        "method": "dspark",
        "model": config.draft_model,
        "num_speculative_tokens": config.num_speculative_tokens,
        "draft_sample_method": "probabilistic",
    }
    if config.attention_backend is not None and current_platform.is_cuda():
        speculative_config["attention_backend"] = config.attention_backend

    runner_config = {
        "block_size": None,
        "trust_remote_code": True,
        "speculative_config": speculative_config,
        "max_model_len": config.max_model_len,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "enforce_eager": config.enforce_eager,
        "enable_chunked_prefill": None,
        "enable_prefix_caching": False,
        "disable_log_stats": False,
        "compilation_config": CompilationConfig(),
    }
    if config.max_num_seqs is not None:
        runner_config["max_num_seqs"] = config.max_num_seqs
    if config.language_model_only:
        runner_config["language_model_only"] = True

    with vllm_runner(config.model, **runner_config) as spec_runner:
        spec_llm = spec_runner.llm
        results = evaluate_gsm8k_offline(
            spec_llm,
            num_questions=config.num_questions,
            max_tokens=config.max_tokens,
            temperature=1.0,
            use_chat_completions=config.use_chat_completions,
            chat_template_kwargs=config.chat_template_kwargs,
        )
        accuracy = results["accuracy"]
        metrics = spec_llm.get_metrics()
        acceptance_rate = compute_acceptance_rate(metrics)
        acceptance_len = compute_acceptance_len(metrics)
        context = f"DSpark target={config.model}, draft={config.draft_model}"
        metrics_summary = (
            f"gsm8k_accuracy={accuracy:.3f}, "
            f"acceptance_rate={acceptance_rate:.3f}, "
            f"acceptance_len={acceptance_len:.3f}"
        )
        print(f"{context}: {metrics_summary}")

        assert accuracy >= config.reference_accuracy * REGRESSION_TOLERANCE, (
            f"{context}: {metrics_summary}"
        )
        assert (
            acceptance_rate >= config.reference_acceptance_rate * REGRESSION_TOLERANCE
        ), f"{context}: {metrics_summary}"
        assert (
            acceptance_len >= config.reference_acceptance_len * REGRESSION_TOLERANCE
        ), f"{context}: {metrics_summary}"


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA FlexAttention"
)
@pytest.mark.parametrize(
    "execution,async_scheduling", [("eager", False), ("full", True)]
)
def test_treespark_thinking_budget_matches_target(
    vllm_runner, execution, async_scheduling
):
    """Budgeted requests must verify trees and force the same end as the target."""
    prompts = [
        "What is 17 + 25? Explain your reasoning.\n<think>",
        "List the first five positive even numbers.\n<think>",
    ]
    budgets = [0, 8]
    params = [
        SamplingParams(
            temperature=0,
            thinking_token_budget=budget,
            max_tokens=budget + 1,
            ignore_eos=True,
            bad_words=["<think>", "</think>"],
            logprobs=5,
        )
        for budget in budgets
    ]
    options = dict(
        enforce_eager=True,
        async_scheduling=async_scheduling,
        attention_config={"backend": "FLEX_ATTENTION"},
        reasoning_parser="qwen3",
        max_model_len=512,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )
    with vllm_runner("Qwen/Qwen3-4B", **options) as baseline:
        llm = baseline.get_llm()
        end_ids = llm.get_tokenizer().encode("</think>", add_special_tokens=False)
        assert len(end_ids) == 1
        expected = llm.generate(prompts, params, use_tqdm=False)

    if execution == "full":
        options["enforce_eager"] = False
        options["compilation_config"] = CompilationConfig(
            mode="VLLM_COMPILE",
            cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64],
        )
    with vllm_runner(
        "Qwen/Qwen3-4B",
        speculative_config={
            "method": "dspark",
            "model": "deepseek-ai/dspark_qwen3_4b_block7",
            "num_speculative_tokens": 7,
            "treespark": {"max_nodes": 16, "max_children": 3, "theta": 0.0},
        },
        **options,
    ) as runner:
        llm = runner.get_llm()
        actual = llm.generate(prompts, params, use_tqdm=False)
        metrics = llm.get_metrics()
        assert get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts") > 0
        assert (
            get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_draft_tokens")
            > 0
        )

    for outputs in (expected, actual):
        assert len(outputs) == len(budgets)
        for output, budget in zip(outputs, budgets, strict=True):
            tokens = output.outputs[0].token_ids
            assert len(tokens) == budget + 1
            assert tokens[-1] == end_ids[0]
            assert end_ids[0] not in tokens[:-1]
    check_logprobs_close(
        outputs_0_lst=[
            (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
            for o in expected
        ],
        outputs_1_lst=[
            (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
            for o in actual
        ],
        name_0="target thinking budget",
        name_1=f"TreeSpark {execution} thinking budget",
        always_check_logprobs=True,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA FlexAttention"
)
@pytest.mark.parametrize(
    "execution,async_scheduling", [("eager", False), ("full", True)]
)
def test_treespark_sampling_masks_follow_accepted_path(
    vllm_runner, execution, async_scheduling
):
    """Export every accepted target support without changing sampled outputs."""
    prompts = [
        "The first five positive even numbers are",
        "The capital city of France is",
    ]
    params = SamplingParams(
        temperature=0.8,
        top_k=5,
        top_p=0.9,
        seed=17,
        max_tokens=32,
        ignore_eos=True,
        logprobs=5,
    )
    options = dict(
        enforce_eager=execution == "eager",
        async_scheduling=async_scheduling,
        attention_config={"backend": "FLEX_ATTENTION"},
        max_model_len=512,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        enable_prefix_caching=False,
        disable_log_stats=False,
        logprobs_mode="processed_logprobs",
        speculative_config={
            "method": "dspark",
            "model": "deepseek-ai/dspark_qwen3_4b_block7",
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
            "treespark": {"max_nodes": 16, "max_children": 3, "theta": 0.0},
        },
    )
    if execution == "full":
        options["compilation_config"] = CompilationConfig(
            mode="VLLM_COMPILE",
            cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64],
        )
    with vllm_runner("Qwen/Qwen3-4B", **options) as baseline:
        expected = baseline.generate_w_logprobs(prompts, params)
    with vllm_runner("Qwen/Qwen3-4B", return_sampling_mask=True, **options) as runner:
        llm = runner.get_llm()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        metrics = llm.get_metrics()
        rounds = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
        nodes = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_draft_tokens"
        )
        accepted = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_accepted_tokens"
        )
        assert rounds > 0 and nodes > 7 * rounds
        assert 0 < accepted <= nodes

    assert len(outputs) == len(prompts)
    for output in outputs:
        completion = output.outputs[0]
        assert len(completion.token_ids) == params.max_tokens
        assert completion.sampling_mask is not None
        assert completion.logprobs is not None
        masks = completion.sampling_mask.token_ids
        assert len(masks) == len(completion.token_ids)
        for token, mask, logprobs in zip(
            completion.token_ids, masks, completion.logprobs, strict=True
        ):
            support = set(mask)
            finite = {
                token_id
                for token_id, value in logprobs.items()
                if math.isfinite(value.logprob)
            }
            assert token in support
            assert len(mask) == len(support)
            if len(support) <= params.logprobs:
                assert finite == support
            else:
                # Top-k boundary ties can outgrow the requested logprob list.
                assert finite <= support and len(finite) >= params.logprobs

    actual = [
        (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
        for o in outputs
    ]
    assert [item[0] for item in actual] == [item[0] for item in expected]
    check_logprobs_close(
        outputs_0_lst=expected,
        outputs_1_lst=actual,
        name_0="TreeSpark without sampling masks",
        name_1=f"TreeSpark {execution} with sampling masks",
        always_check_logprobs=True,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA FlexAttention"
)
def test_treespark_kv_commit_graph_matches_same_full_tree(vllm_runner, monkeypatch):
    """Only switch commit; fallback-only runs must not count as validation."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    args = argparse.Namespace(
        target="Qwen/Qwen3-4B",
        draft="deepseek-ai/dspark_qwen3_4b_block7",
        batch_size=1,
        worker="adapt0.05",
        execution="full",
        async_scheduling=False,
        generic_attention=False,
        draft_sample_method=None,
        draft_topk=None,
        gpu_tree_expand=True,
        beam_width=8,
        profile=None,
    )
    bench = Path(__file__).resolve().parents[6] / "benchmarks/benchmark_treespark.py"
    engine_options = runpy.run_path(str(bench))["engine_options"]
    outputs = []
    for enabled in (False, True):
        args.commit_kv_cudagraph = enabled
        opts = engine_options(args, max_model_len=384)
        with vllm_runner(opts.pop("model"), **opts) as runner:
            # Reuse the same request slot for two different prompts.
            outputs.append(
                [
                    runner.generate_greedy([prompt], 32)[0][0]
                    for prompt in (
                        "The first five positive even numbers are",
                        "Count from 1 to 30:",
                    )
                ]
            )
            (state,) = runner.get_llm().collective_rpc(
                "get_model_runner_execution_state"
            )
            commit = state["treespark_commit_kv"]
            if enabled:
                assert commit is not None and commit["replays"] > 0
            else:
                assert commit is None
    assert outputs[0] == outputs[1]
