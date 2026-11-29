# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare TreeSpark KV commit off/on with local checkpoints on one GPU."""

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TREES = ("chain7", "adapt0.05")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def same_answers(left, right, label):
    if not left or len(left) != len(right):
        raise ValueError(f"{label}: missing requests or request counts differ")
    keys = ("dataset", "index", "prompt_tokens", "token_ids", "finish_reason")
    for a, b in zip(left, right, strict=True):
        if not a["token_ids"] or any(a[k] != b[k] for k in keys):
            raise ValueError(
                f"{label}: different output for {a['dataset']}[{a['index']}]"
            )


def trace_for(folder, mode, *markers, kernels=(), forbidden=()):
    # A graph replay annotation alone also matches the unfused PyTorch fallback.
    paths = (folder / "traces" / mode).glob(f"{mode}-request1_*.pt.trace.json*")
    errors = []
    for path in sorted(paths):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            events = json.load(f)["traceEvents"]
        names = {e.get("name") for e in events}
        gpu = {e["name"] for e in events if e.get("cat") == "kernel"}
        missing = set(markers) - names
        missing.update(k for k in kernels if not any(k in name for name in gpu))
        unexpected = set(forbidden) & names
        if not missing and not unexpected:
            return path
        errors.append(
            f"{path.name}: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    raise ValueError(f"{folder}/{mode}: " + ("; ".join(errors) or "no request1 trace"))


def compare(old, new, mode, diagnostic, repeats, *, off_on, num_requests=None):
    a, b = (read(d / f"{mode}.json") for d in (old, new))
    if a["input_token_ids_sha256"] != b["input_token_ids_sha256"]:
        raise ValueError(f"{mode}: inputs differ")
    previous = 0
    measured = 0
    for x, y in zip(a["passes"], b["passes"], strict=True):
        phase, i = y["phase"], y["repeat"]
        if (phase, i) != (x["phase"], x["repeat"]):
            raise ValueError(f"{mode}: pass order differs")
        (reference,) = x["worker_execution_state"]
        (candidate,) = y["worker_execution_state"]
        stats = candidate["treespark_commit_kv"]
        if (reference["treespark_commit_kv"] is None) != off_on or not stats:
            raise ValueError(f"{mode}: wrong switch or graph not captured")
        delta = stats["replays"] - previous
        previous = stats["replays"]
        if phase == "measurement":
            measured += 1
            name = f"{mode}-rep{i}-outputs.json"
            before, after = (read(d / name) for d in (old, new))
            same_answers(before, after, name)
            if num_requests is not None and len(after) != num_requests:
                raise ValueError(f"{mode} pass {i}: expected {num_requests} requests")
            if x["metrics"] != y["metrics"]:
                raise ValueError(f"{mode} pass {i}: draft metrics differ")
            if (mode == "chain7" and delta != 0) or (mode != "chain7" and delta <= 0):
                raise ValueError(
                    f"{mode} pass {i}: unexpected KV graph replay delta {delta}"
                )
            print(
                f"{mode} pass {i}: {len(after)} outputs and draft counts match; "
                f"{delta} KV replays"
            )
    if measured != repeats:
        raise ValueError(f"{mode}: incomplete measurements")
    if diagnostic:
        name = f"{mode}-profile.json"
        same_answers(read(old / name)["requests"], read(new / name)["requests"], name)
        for folder, suffix in ((old, "eager"), (new, "graph")):
            marker = (
                "treespark.commit"
                if mode == "chain7"
                else f"treespark.commit.kv_{suffix}"
            )
            print(trace_for(folder, mode, marker))
    else:
        t0, t1 = (
            read(d / "summary.json")["modes"][mode]["tok_per_s_median"]
            for d in (old, new)
        )
        print(f"{mode}: {t0:.2f} -> {t1:.2f} tok/s ({(t1 / t0 - 1):+.1%})")


def compare_saved(baseline, candidate, profile=None):
    """Check two already completed performance runs; never start a model."""
    a, b = (read(d / "manifest.json") for d in (baseline, candidate))
    if any(m["status"] != "completed" or m["arguments"]["profile"] for m in (a, b)):
        raise ValueError("Use completed, unprofiled performance directories")
    if a["dataset_sha256"] != b["dataset_sha256"] or a["prompts"] != b["prompts"]:
        raise ValueError("Dataset or selected prompts differ")
    for key in (
        "target",
        "draft",
        "execution",
        "commit_kv_cudagraph",
        "gpu_tree_expand",
        "beam_width",
        "skip",
        "async_scheduling",
        "generic_attention",
        "draft_sample_method",
        "draft_topk",
        "per_dataset",
        "max_new_tokens",
        "batch_size",
        "warmup",
        "repeats",
    ):
        if a["arguments"][key] != b["arguments"][key]:
            raise ValueError(f"Benchmark settings differ: {key}")
    for mode in TREES:
        compare(
            baseline,
            candidate,
            mode,
            False,
            b["arguments"]["repeats"],
            off_on=False,
            num_requests=len(a["prompts"]),
        )
        if profile is not None:
            report = read(profile / f"{mode}-profile.json")
            if report["mode"] != mode or report["profiler"] != "torch":
                raise ValueError(f"{mode}: expected a torch profile")
            requests = report["requests"]
            answers = read(candidate / f"{mode}-rep1-outputs.json")
            same_answers(answers[: len(requests)], requests, f"{mode} profile")
            markers = [
                "treespark.stage_attention",
                "treespark.verify_path",
                "treespark.commit",
            ]
            kernels = ["_stage_tree_attention_kernel"]
            forbidden = ()
            if mode == "chain7":
                forbidden = ("treespark.commit.kv_eager", "treespark.commit.kv_graph")
            else:
                markers.append("treespark.commit.kv_graph")
                kernels.extend(
                    ["_copy_kv_rows_fused_kernel", "_copy_2d_rows_fused_kernel"]
                )
            print(
                trace_for(profile, mode, *markers, kernels=kernels, forbidden=forbidden)
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    smoke = sub.add_parser("smoke")
    perf = sub.add_parser("perf")
    for parser in (smoke, perf):
        parser.add_argument(
            "--assets", type=Path, required=True, help="TreeSpark assets folder"
        )
    smoke.add_argument("--full-request", action="store_true", help="start at prefill")
    saved = sub.add_parser(
        "compare", help="Compare existing perf results without rerunning either model"
    )
    saved.add_argument("--baseline", type=Path, required=True)
    saved.add_argument("--candidate", type=Path, required=True)
    saved.add_argument(
        "--profile",
        type=Path,
        help="Check the candidate diagnostic run and Perfetto trace markers",
    )
    args = p.parse_args()
    if args.stage == "compare":
        compare_saved(args.baseline, args.candidate, args.profile)
        return
    diagnostic = args.stage == "smoke"
    assets = args.assets.resolve()
    runs = assets / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"commit-kv-{args.stage}-", dir=runs))
    print(f"Results: {root}", flush=True)
    env = os.environ.copy()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO), env.get("PYTHONPATH")))
    )
    repeats = 1 if diagnostic else 3
    common = [
        sys.executable,
        "-P",
        "-u",
        str(REPO / "benchmarks/benchmark_treespark.py"),
        "--target",
        str(assets / "checkpoints/Qwen3-4B"),
        "--draft",
        str(assets / "checkpoints/dspark_qwen3_4b_block7"),
        "--data-dir",
        str(assets / "eval_datasets"),
        "--execution",
        "full",
        "--skip",
        "8",
        "--per-dataset",
        "1" if diagnostic else "17",
        "--batch-size",
        "1",
        "--warmup",
        "1",
        "--repeats",
        str(repeats),
        "--max-new-tokens",
        "150",
        "--draft-sample-method",
        "greedy",
    ]
    if diagnostic:
        common += [
            "--profile",
            "torch",
            "--profile-requests",
            "1",
            "--profile-delay",
            "0" if args.full_request else "2",
            "--profile-steps",
            "256" if args.full_request else "20",
        ]
    for enabled in (False, True):
        modes = (*TREES, "dspark") if not diagnostic and not enabled else TREES
        cmd = [
            *common,
            "--output",
            str(root / ("on" if enabled else "off")),
            "--modes",
            *modes,
        ]
        if enabled:
            cmd.append("--commit-kv-cudagraph")
        subprocess.run(cmd, cwd=REPO, env=env, check=True)
    for mode in TREES:
        compare(root / "off", root / "on", mode, diagnostic, repeats, off_on=True)
    if not diagnostic:
        baseline = read(root / "off/summary.json")["modes"]["dspark"]
        print(f"Matched DSpark: {baseline['tok_per_s_median']:.2f} tok/s")
    print(f"Results: {root}")


if __name__ == "__main__":
    main()
