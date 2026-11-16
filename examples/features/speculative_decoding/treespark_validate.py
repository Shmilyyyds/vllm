# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare local Qwen3 target, DSpark and TreeSpark in separate processes.

This checks deterministic token agreement and sampled-token raw logprobs.
The top-k=1 case exercises stochastic verification with a point-mass target;
it does not establish correctness for general stochastic distributions.
With --sampling-mask, only the top-k=1 control runs and logprobs are processed.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

MODES = ("target", "dspark", "treespark")
EXECUTIONS = {
    "eager": "NONE",
    "compile": "NONE",
    "piecewise": "PIECEWISE",
    "full": "FULL_AND_PIECEWISE",
}
PROMPTS = [
    "The first five positive even numbers are",
    "The capital city of France is",
    "请用中文解释为什么一年有四个季节：",
    'def fibonacci(n):\n    """Return the first n Fibonacci numbers."""\n',
]
CASES = {
    "greedy": {"temperature": 0.0},
    "stochastic_topk1": {"temperature": 0.8, "top_k": 1},
}
METRICS = {
    "draft_rounds": "vllm:spec_decode_num_drafts",
    "verified_nodes": "vllm:spec_decode_num_draft_tokens",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens",
}


def sampling_cases(args: argparse.Namespace) -> dict:
    if args.sampling_mask:
        return {"stochastic_topk1": CASES["stochastic_topk1"]}
    return CASES


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_metrics(llm) -> dict[str, int]:
    snapshot = llm.get_metrics()
    return {
        key: sum(
            int(metric.value)
            for metric in snapshot
            if metric.name == name and hasattr(metric, "value")
        )
        for key, name in METRICS.items()
    }


def worker_execution_state(worker) -> dict:
    runner = worker.model_runner
    compilation = runner.vllm_config.compilation_config
    draft_layers = getattr(runner.speculator, "draft_attn_layer_names", set())

    def graph_state(manager):
        if manager is None:
            return None
        return {
            "mode": manager.cudagraph_mode.name,
            "captured_full_graphs": len(manager.graphs),
        }

    return {
        "compilation_mode": getattr(compilation.mode, "name", compilation.mode),
        "target_graphs": graph_state(runner.cudagraph_manager),
        "draft_graphs": graph_state(
            getattr(runner.speculator, "query_cudagraph_manager", None)
        ),
        "attention_backends": sorted(
            {
                group.backend.get_name()
                for groups in runner.attn_groups
                for group in groups
            }
        ),
        "draft_sample_method": (
            runner.speculator.speculative_config.draft_sample_method
            if runner.speculator is not None
            else None
        ),
        "draft_topk": getattr(runner.speculator, "_draft_topk", None),
        "attention_builders": [
            {
                "backend": group.backend.get_name(),
                "draft": all(name in draft_layers for name in group.layer_names),
                "direct_build": getattr(builder, "direct_build", None),
                "cache_block_size": getattr(builder, "block_size", None),
                "q_block_size": getattr(builder, "q_block_size", None),
                "kv_block_size": getattr(builder, "kv_block_size", None),
            }
            for groups in runner.attn_groups
            for group in groups
            for builder in group.metadata_builders
        ],
        "async_scheduling": runner.vllm_config.scheduler_config.async_scheduling,
        "note": "Worker configuration and capture state do not prove graph replay.",
    }


def prepare_thinking_prompts(llm) -> tuple[list[dict], list[int]]:
    tokenizer = llm.get_tokenizer()
    reasoning = llm.llm_engine.vllm_config.reasoning_config
    start_ids = list(reasoning.reasoning_start_token_ids or [])
    end_ids = list(reasoning.reasoning_end_token_ids or [])
    if not start_ids or len(end_ids) != 1:
        raise RuntimeError("Thinking validation requires Qwen3 reasoning markers")
    prompts = []
    for prompt in PROMPTS:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        if rendered.rstrip().endswith("<think>"):
            rendered = rendered.rstrip()
        else:
            rendered += "<think>"
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        if tokens[-len(start_ids) :] != start_ids:
            raise RuntimeError("The prompt must end exactly at the thinking marker")
        prompts.append({"prompt_token_ids": tokens})
    return prompts, end_ids


def serialize_logprobs(logprobs, *, sampling_mask: bool) -> list[dict]:
    records = []
    for row in logprobs:
        values = {}
        for token, value in row.items():
            score = float(value.logprob)
            if sampling_mask and score == -math.inf:
                values[str(token)] = None
            elif math.isfinite(score):
                values[str(token)] = score
            else:
                raise RuntimeError("Unexpected nonfinite output logprob")
        records.append(values)
    return records


def validate_sampling_masks(
    tokens, masks, logprobs, vocab_size: int
) -> list[list[int]]:
    if masks is None:
        raise RuntimeError("Missing sampling masks")
    if len(masks) != len(tokens):
        raise RuntimeError("Sampling masks are not aligned with output tokens")
    for token, support, row in zip(tokens, masks, logprobs, strict=True):
        if (
            not support
            or len(support) != len(set(support))
            or any(
                type(value) is not int or not 0 <= value < vocab_size
                for value in support
            )
            or token not in support
        ):
            raise RuntimeError("Invalid sampling support or missing sampled token")
        finite = {
            token_id for token_id, value in row.items() if math.isfinite(value.logprob)
        }
        if finite != set(support):
            raise RuntimeError("Sampling support disagrees with processed logprobs")
        if len(support) != 1:
            raise RuntimeError(
                "Top-k=1 kept tied logits; this run cannot be a deterministic control"
            )
        if token not in row or not math.isclose(
            row[token].logprob, 0.0, rel_tol=0, abs_tol=1e-5
        ):
            raise RuntimeError("A singleton support must have sampled logprob zero")
    return masks


def run_worker(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    options = dict(
        model=str(args.target),
        dtype="bfloat16",
        enforce_eager=args.execution == "eager",
        async_scheduling=args.async_scheduling,
        attention_config={"backend": "FLEX_ATTENTION"},
        max_model_len=512,
        max_num_seqs=2,
        max_num_batched_tokens=max(128, args.max_nodes + 1),
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        disable_log_stats=False,
        logprobs_mode="processed_logprobs" if args.sampling_mask else "raw_logprobs",
        seed=17,
    )
    if args.sampling_mask:
        options["return_sampling_mask"] = True
    if args.thinking_budget is not None:
        options["reasoning_parser"] = "qwen3"
    if args.generic_attention:
        options["block_size"] = 16
        options["attention_config"]["flex_attn_kv_block_size"] = 32
    if args.execution != "eager":
        options["compilation_config"] = {
            "mode": "VLLM_COMPILE",
            "cudagraph_mode": EXECUTIONS[args.execution],
        }
    if args.worker != "target":
        speculative_config = {
            "method": "dspark",
            "model": str(args.draft),
            "num_speculative_tokens": 7,
        }
        if args.generic_attention:
            speculative_config["attention_backend"] = "FLEX_ATTENTION"
        if args.draft_sample_method is not None:
            speculative_config["draft_sample_method"] = args.draft_sample_method
        if args.draft_topk is not None:
            speculative_config["dspark_draft_topk"] = args.draft_topk
        if args.worker == "treespark":
            speculative_config["treespark"] = {
                "max_nodes": args.max_nodes,
                "max_children": args.max_children,
                "theta": args.theta,
            }
        options["speculative_config"] = speculative_config

    llm = LLM(**options)
    resolved_async = llm.llm_engine.vllm_config.scheduler_config.async_scheduling
    if resolved_async != args.async_scheduling:
        raise RuntimeError("The engine did not use the requested scheduling mode")
    prompts = PROMPTS
    end_ids = None
    if args.thinking_budget is not None:
        prompts, end_ids = prepare_thinking_prompts(llm)
    cases = sampling_cases(args)
    result = {
        "mode": args.worker,
        "execution": args.execution,
        "engine_options": options,
        "validation": {
            "max_tokens": args.max_tokens,
            "ignore_eos": not args.respect_eos,
            "sampling_cases": cases,
        },
        "cases": {},
    }
    if args.sampling_mask:
        result["validation"]["sampling_mask"] = True
    if args.thinking_budget is not None:
        result["validation"]["thinking_token_budget"] = args.thinking_budget
        result["validation"]["reasoning_end_token_ids"] = end_ids
    for case, sampling in cases.items():
        print(f"RUN {args.worker}/{case}", flush=True)
        before = read_metrics(llm)
        request_options = dict(sampling)
        if args.thinking_budget is not None:
            request_options.update(
                thinking_token_budget=args.thinking_budget,
                bad_words=["<think>", "</think>"],
            )
        outputs = llm.generate(
            prompts,
            SamplingParams(
                **request_options,
                max_tokens=args.max_tokens,
                ignore_eos=not args.respect_eos,
                logprobs=5,
                seed=17,
            ),
            use_tqdm=False,
        )
        after = read_metrics(llm)
        records = []
        if len(outputs) != len(PROMPTS):
            raise RuntimeError(f"{args.worker}/{case}: missing request outputs")
        for prompt, output in zip(PROMPTS, outputs):
            completion = output.outputs[0]
            tokens = list(completion.token_ids)
            if len(tokens) > args.max_tokens or (
                not args.respect_eos and len(tokens) != args.max_tokens
            ):
                raise RuntimeError(
                    f"{args.worker}/{case}: expected {args.max_tokens} tokens, "
                    f"got {len(tokens)}; finish_reason={completion.finish_reason}"
                )
            logprobs = completion.logprobs
            if logprobs is None or len(logprobs) != len(tokens):
                raise RuntimeError(f"{args.worker}/{case}: missing logprobs")
            record = {
                "prompt": prompt,
                "prompt_token_ids": output.prompt_token_ids,
                "token_ids": tokens,
                "text": completion.text,
                "finish_reason": completion.finish_reason,
                "stop_reason": completion.stop_reason,
                "logprobs": serialize_logprobs(
                    logprobs, sampling_mask=args.sampling_mask
                ),
            }
            if args.sampling_mask:
                record["sampling_mask"] = validate_sampling_masks(
                    tokens,
                    completion.sampling_mask.token_ids
                    if completion.sampling_mask is not None
                    else None,
                    logprobs,
                    llm.llm_engine.vllm_config.model_config.get_vocab_size(),
                )
            if args.thinking_budget is not None:
                assert end_ids is not None
                end_position = (
                    tokens.index(end_ids[0]) if end_ids[0] in tokens else None
                )
                if end_position != args.thinking_budget:
                    raise RuntimeError(
                        f"{args.worker}/{case}: expected forced </think> at output "
                        f"index {args.thinking_budget}, got {end_position}"
                    )
                record["thinking_budget"] = {
                    "budget": args.thinking_budget,
                    "forced_end_position": end_position,
                    "end_token_ids": end_ids,
                }
            records.append(record)
        metrics = {key: after[key] - before[key] for key in METRICS}
        result["cases"][case] = {"outputs": records, "metrics": metrics}
        result["worker_execution"] = llm.collective_rpc(worker_execution_state)
        write_json(args.output_dir / f"{args.worker}.json", result)
        print(f"DONE {args.worker}/{case}: {metrics}", flush=True)


def compare_outputs(
    reference: list,
    actual: list,
    atol: float,
    *,
    sampling_mask: bool = False,
    thinking_budget: int | None = None,
) -> tuple[list, float]:
    mismatches = []
    max_error = 0.0
    if len(reference) != len(actual):
        mismatches.append(
            {"kind": "request_count", "expected": len(reference), "actual": len(actual)}
        )
    for prompt_index, (expected, observed) in enumerate(zip(reference, actual)):
        context = {"prompt_index": prompt_index}
        if expected["prompt"] != observed["prompt"] or (
            "prompt_token_ids" in expected
            and expected["prompt_token_ids"] != observed.get("prompt_token_ids")
        ):
            mismatches.append({**context, "kind": "input_mismatch"})
            continue
        if sampling_mask:
            for side, record in (("reference", expected), ("actual", observed)):
                masks = record.get("sampling_mask")
                if not isinstance(masks, list) or masks != [
                    [token] for token in record["token_ids"]
                ]:
                    mismatches.append(
                        {**context, "kind": "invalid_sampling_mask", "side": side}
                    )
            if expected.get("sampling_mask") != observed.get("sampling_mask"):
                mismatches.append({**context, "kind": "sampling_mask"})
        if thinking_budget is not None:
            for side, record in (("reference", expected), ("actual", observed)):
                thinking = record.get("thinking_budget", {})
                end_ids = thinking.get("end_token_ids", [])
                tokens = record["token_ids"]
                if (
                    thinking.get("budget") != thinking_budget
                    or thinking.get("forced_end_position") != thinking_budget
                    or len(end_ids) != 1
                    or end_ids[0] not in tokens
                    or tokens.index(end_ids[0]) != thinking_budget
                ):
                    mismatches.append(
                        {**context, "kind": "invalid_thinking_budget", "side": side}
                    )
        if len(expected["token_ids"]) != len(observed["token_ids"]):
            mismatches.append(
                {
                    **context,
                    "kind": "output_length",
                    "expected": len(expected["token_ids"]),
                    "actual": len(observed["token_ids"]),
                }
            )
        for position, (want, got) in enumerate(
            zip(expected["token_ids"], observed["token_ids"])
        ):
            context = {"prompt_index": prompt_index, "position": position}
            if want != got:
                mismatches.append(
                    {**context, "kind": "token", "expected": want, "actual": got}
                )
                # After the first divergence the contexts differ.
                break
            left = expected["logprobs"][position][str(want)]
            right = observed["logprobs"][position][str(got)]
            if any(
                not isinstance(score, (int, float)) or not math.isfinite(score)
                for score in (left, right)
            ):
                mismatches.append({**context, "kind": "invalid_sampled_token_logprob"})
                continue
            max_error = max(max_error, abs(left - right))
            if not math.isclose(left, right, rel_tol=0, abs_tol=atol):
                mismatches.append(
                    {
                        **context,
                        "kind": "sampled_token_logprob",
                        "expected": left,
                        "actual": right,
                    }
                )
        if "finish_reason" in expected and expected["finish_reason"] != observed.get(
            "finish_reason"
        ):
            mismatches.append({"prompt_index": prompt_index, "kind": "finish_reason"})
    return mismatches, max_error


def reference_mismatches(reference: dict, actual: dict) -> list:
    mismatches = []
    ignored = {"enforce_eager", "compilation_config"}
    expected_options = {
        key: value
        for key, value in reference["engine_options"].items()
        if key not in ignored
    }
    actual_options = {
        key: value
        for key, value in actual["engine_options"].items()
        if key not in ignored
    }
    if not reference["engine_options"].get("enforce_eager"):
        mismatches.append({"kind": "reference_is_not_eager"})
    if expected_options != actual_options:
        mismatches.append({"kind": "reference_engine_options_differ"})
    expected_validation = reference.get("validation")
    if expected_validation is not None:
        if expected_validation != actual["validation"]:
            mismatches.append({"kind": "reference_sampling_options_differ"})
    elif not actual["validation"]["ignore_eos"] or any(
        len(record["token_ids"]) != actual["validation"]["max_tokens"]
        for case in reference["cases"].values()
        for record in case["outputs"]
    ):
        mismatches.append({"kind": "legacy_reference_output_cap_or_eos_differ"})
    return mismatches


def compare(args: argparse.Namespace) -> bool:
    def load(directory):
        return {
            mode: json.loads((directory / f"{mode}.json").read_text(encoding="utf-8"))
            for mode in MODES
        }

    results = load(args.output_dir)
    eager_results = load(args.reference_dir) if args.reference_dir else None
    cases = sampling_cases(args)
    report = {
        "execution": args.execution,
        "reference_dir": str(args.reference_dir) if args.reference_dir else None,
        "logprob_atol": args.logprob_atol,
        "comparisons": [],
        "coverage": [],
        "passed": True,
    }
    comparisons = [(mode, "target", results["target"]) for mode in MODES[1:]]
    if eager_results is not None:
        comparisons.extend(
            (mode, "eager_same_mode", eager_results[mode]) for mode in MODES
        )
    for mode, reference_kind, reference_result in comparisons:
        for case in cases:
            reference = reference_result["cases"][case]["outputs"]
            actual = results[mode]["cases"][case]["outputs"]
            mismatches, max_error = compare_outputs(
                reference,
                actual,
                args.logprob_atol,
                sampling_mask=args.sampling_mask,
                thinking_budget=args.thinking_budget,
            )
            if reference_kind == "eager_same_mode":
                mismatches = (
                    reference_mismatches(reference_result, results[mode]) + mismatches
                )
            passed = not mismatches
            report["passed"] &= passed
            report["comparisons"].append(
                {
                    "mode": mode,
                    "case": case,
                    "reference": reference_kind,
                    "passed": passed,
                    "input_token_ids_checked": all(
                        "prompt_token_ids" in record for record in reference
                    ),
                    "max_sampled_token_logprob_error": max_error,
                    "mismatches": mismatches,
                }
            )
            status = "PASS" if passed else "FAIL"
            print(
                f"{status} {mode}/{case} vs {reference_kind}: "
                f"max_logprob_error={max_error:.6f}, mismatches={len(mismatches)}",
                flush=True,
            )
            if mismatches:
                print(f"First mismatch: {mismatches[0]}", flush=True)

    require_default_coverage = (
        args.max_tokens == 64
        and not args.respect_eos
        and args.max_nodes == 16
        and args.max_children == 3
        and args.theta == 0
        and (args.draft_topk is None or args.draft_topk > 1)
    )
    for mode in MODES[1:]:
        for case in cases:
            metrics = results[mode]["cases"][case]["metrics"]
            rounds = metrics["draft_rounds"]
            nodes = metrics["verified_nodes"]
            speculation = rounds > 0 and nodes > 0 and metrics["accepted_tokens"] > 0
            wide_tree = mode == "treespark" and rounds > 0 and nodes > 7 * rounds
            passed = not require_default_coverage or (
                speculation and (mode != "treespark" or wide_tree)
            )
            required = require_default_coverage
            expected_tree_shape = None
            if mode == "treespark" and args.max_tokens == 64 and not args.respect_eos:
                if args.theta == 1:
                    required = True
                    expected_tree_shape = "empty"
                    passed = nodes == 0 and metrics["accepted_tokens"] == 0
                    if args.async_scheduling:
                        passed &= rounds > 0
                elif args.draft_topk == 1:
                    required = True
                    expected_tree_shape = "chain"
                    passed = speculation and nodes <= 7 * rounds
            feature_tree_required = (
                mode == "treespark"
                and (args.sampling_mask or args.thinking_budget is not None)
                and args.theta < 1
            )
            if feature_tree_required:
                required = True
                passed &= rounds > 0 and nodes > 0
            report["passed"] &= passed
            report["coverage"].append(
                {
                    "mode": mode,
                    "case": case,
                    "required": required,
                    "passed": passed,
                    "expected_tree_shape": expected_tree_shape,
                    "speculation_exercised": speculation,
                    "average_tree_width_above_seven": wide_tree,
                    "feature_tree_activity_required": feature_tree_required,
                    "metrics": metrics,
                }
            )
            print(
                f"COVERAGE {mode}/{case}: speculation={speculation}, "
                f"wide_tree={wide_tree}, required={required}, "
                f"expected_tree_shape={expected_tree_shape}",
                flush=True,
            )
    write_json(args.output_dir / "comparison.json", report)
    return report["passed"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", type=Path, required=True, help="Local Qwen3 weights"
    )
    parser.add_argument(
        "--draft", type=Path, required=True, help="Local DSpark weights"
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--execution",
        choices=EXECUTIONS,
        default="eager",
        help="Model compilation and CUDA graph execution to validate",
    )
    parser.add_argument("--max-nodes", type=int, default=16)
    parser.add_argument(
        "--async-scheduling",
        action="store_true",
        help="Validate async scheduling for all three modes",
    )
    parser.add_argument(
        "--generic-attention",
        action="store_true",
        help="Use 16-token KV pages and 32-token Flex blocks in all modes",
    )
    parser.add_argument(
        "--sampling-mask",
        action="store_true",
        help="Validate per-token masks and processed logprobs with top-k=1 only",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        help="Force Qwen3 to end thinking after this many generated tokens",
    )
    parser.add_argument("--max-children", type=int, default=3)
    parser.add_argument("--theta", type=float, default=0.0)
    parser.add_argument(
        "--draft-sample-method",
        choices=("greedy", "probabilistic"),
        help="Draft policy for DSpark and TreeSpark; omit to use vLLM's default",
    )
    parser.add_argument(
        "--draft-topk",
        type=int,
        help="Project the Markov head onto the top-k base-logit candidates",
    )
    parser.add_argument(
        "--respect-eos",
        action="store_true",
        help="Allow EOS to terminate a request before --max-tokens",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="Also compare with same-mode JSON outputs from an eager validation run",
    )
    parser.add_argument(
        "--logprob-atol",
        type=float,
        default=0.1,
        help="Absolute tolerance for sampled-token logprobs (default: 0.1)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(f"treespark-validation-{datetime.now():%Y%m%d-%H%M%S}"),
        help="New directory for generated outputs and comparison.json",
    )
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.draft_topk is not None and args.draft_topk < 1:
        parser.error("--draft-topk must be positive")
    if not 1 <= args.max_tokens <= 256:
        parser.error("--max-tokens must be between 1 and 256")
    if args.thinking_budget is not None and not (
        0 <= args.thinking_budget < args.max_tokens
    ):
        parser.error("--thinking-budget must be non-negative and below --max-tokens")
    if not 1 <= args.max_nodes <= 256:
        parser.error("--max-nodes must be between 1 and 256")
    if args.max_children < 1:
        parser.error("--max-children must be positive")
    if not math.isfinite(args.theta) or not 0 <= args.theta <= 1:
        parser.error("--theta must be finite and between 0 and 1")
    if not math.isfinite(args.logprob_atol) or args.logprob_atol < 0:
        parser.error("--logprob-atol must be finite and non-negative")
    for field in ("target", "draft"):
        path = getattr(args, field).resolve()
        if not (path / "config.json").is_file():
            parser.error(f"Missing local checkpoint: {path / 'config.json'}")
        setattr(args, field, path)
    args.output_dir = args.output_dir.resolve()
    if args.reference_dir:
        args.reference_dir = args.reference_dir.resolve()
        for mode in MODES:
            if not (args.reference_dir / f"{mode}.json").is_file():
                parser.error(f"Missing reference results: {args.reference_dir / mode}")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.worker:
        run_worker(args)
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Results: {args.output_dir}", flush=True)
    for mode in MODES:
        print(f"START {mode}", flush=True)
        command = [
            sys.executable,
            "-P",
            "-u",
            str(Path(__file__).resolve()),
            "--target",
            str(args.target),
            "--draft",
            str(args.draft),
            "--max-tokens",
            str(args.max_tokens),
            "--execution",
            args.execution,
            "--max-nodes",
            str(args.max_nodes),
            "--max-children",
            str(args.max_children),
            "--theta",
            str(args.theta),
            "--worker",
            mode,
            "--output-dir",
            str(args.output_dir),
        ]
        if args.respect_eos:
            command.append("--respect-eos")
        if args.async_scheduling:
            command.append("--async-scheduling")
        if args.generic_attention:
            command.append("--generic-attention")
        if args.sampling_mask:
            command.append("--sampling-mask")
        if args.thinking_budget is not None:
            command.extend(["--thinking-budget", str(args.thinking_budget)])
        if args.draft_sample_method is not None:
            command.extend(["--draft-sample-method", args.draft_sample_method])
        if args.draft_topk is not None:
            command.extend(["--draft-topk", str(args.draft_topk)])
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            print(f"FAIL {mode}: subprocess exit={completed.returncode}", flush=True)
            return 1
    passed = compare(args)
    print(f"Report: {args.output_dir / 'comparison.json'}", flush=True)
    print("PASS TreeSpark correctness checks" if passed else "FAIL correctness checks")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
