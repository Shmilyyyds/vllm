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


def trace_for(folder, mode, marker):
    # Check the commit annotation, not a graph launch in target/draft forward.
    paths = list((folder / "traces" / mode).glob(f"{mode}-request1_*.pt.trace.json*"))
    for path in sorted(paths):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            if any(e.get("name") == marker for e in json.load(f)["traceEvents"]):
                return path
    raise ValueError(f"{folder}/{mode}: no trace with {marker}")


def compare(root, mode, diagnostic, repeats):
    off, on = root / "off", root / "on"
    a, b = (read(d / f"{mode}.json") for d in (off, on))
    if a["input_token_ids_sha256"] != b["input_token_ids_sha256"]:
        raise ValueError(f"{mode}: inputs differ")
    previous = 0
    measured = 0
    for x, y in zip(a["passes"], b["passes"], strict=True):
        phase, i = y["phase"], y["repeat"]
        if (phase, i) != (x["phase"], x["repeat"]):
            raise ValueError(f"{mode}: pass order differs")
        (disabled,) = x["worker_execution_state"]
        (enabled,) = y["worker_execution_state"]
        stats = enabled["treespark_commit_kv"]
        if disabled["treespark_commit_kv"] is not None or not stats:
            raise ValueError(f"{mode}: wrong switch or graph not captured")
        delta = stats["replays"] - previous
        previous = stats["replays"]
        if phase == "measurement":
            measured += 1
            name = f"{mode}-rep{i}-outputs.json"
            same_answers(read(off / name), read(on / name), name)
            if delta <= 0 or x["metrics"] != y["metrics"]:
                raise ValueError(f"{mode} pass {i}: no replays or draft metrics differ")
            print(f"{mode} pass {i}: token IDs and draft counts match")
            if not diagnostic:
                print(f"  commit graph replays in measured pass: {delta}")
    if measured != repeats:
        raise ValueError(f"{mode}: incomplete measurements")
    if diagnostic:
        name = f"{mode}-profile.json"
        same_answers(read(off / name)["requests"], read(on / name)["requests"], name)
        for folder, suffix in ((off, "eager"), (on, "graph")):
            print(trace_for(folder, mode, f"treespark.commit.kv_{suffix}"))
    else:
        old, new = (
            read(d / "summary.json")["modes"][mode]["tok_per_s_median"]
            for d in (off, on)
        )
        print(f"{mode}: {old:.2f} -> {new:.2f} tok/s ({(new / old - 1):+.1%})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("smoke", "perf"))
    p.add_argument("--assets", type=Path, required=True, help="TreeSpark assets folder")
    p.add_argument(
        "--full-request", action="store_true", help="smoke: start at prefill"
    )
    args = p.parse_args()
    diagnostic = args.stage == "smoke"
    if args.full_request and not diagnostic:
        p.error("--full-request only applies to smoke")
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
        compare(root, mode, diagnostic, repeats)
    if not diagnostic:
        baseline = read(root / "off/summary.json")["modes"]["dspark"]
        print(f"Matched DSpark: {baseline['tok_per_s_median']:.2f} tok/s")
    print(f"Results: {root}")


if __name__ == "__main__":
    main()
