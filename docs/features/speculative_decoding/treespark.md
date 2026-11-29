# TreeSpark for DSpark

TreeSpark extends DSpark with a tree of draft tokens. The target evaluates
the anchor and candidates in one forward pass. Each candidate attends to the
committed context and its own ancestors. Verification keeps the accepted path
and compacts its KV entries into the request's regular paged cache.

## Serve a Qwen3 checkpoint

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve Qwen/Qwen3-4B \
  --dtype bfloat16 \
  --attention-backend FLEX_ATTENTION \
  --enforce-eager --no-async-scheduling \
  --max-model-len 2048 --max-num-seqs 8 --max-num-batched-tokens 512 \
  --speculative-config '{
    "method": "dspark",
    "model": "deepseek-ai/dspark_qwen3_4b_block7",
    "num_speculative_tokens": 7,
    "treespark": {
      "max_nodes": 32,
      "max_children": 8,
      "theta": 0.02,
      "theta_ladder": [[4, 0.0, 0.02], [8, 1.0, 0.05]]
    }
  }'
```

Use the same configuration dictionary as `LLM(speculative_config=...)`
for offline generation. `num_speculative_tokens` controls the depth and
DSpark backbone width. `max_nodes` separately controls target verification
capacity. Set `theta` to zero to disable threshold pruning.

Each `theta_ladder` row is `[max_batch_size, max_temperature, theta]`.
The first matching row wins, with both limits inclusive. The batch count is
the number of requests that emitted tokens in the step that produced the
draft. When no row matches, TreeSpark uses the configured `theta`. Set
`chain_min_batch_size` to limit proposals to a single branch from that
batch size upward. Tune the ladder and the optional `calibration_a` and
`calibration_b` for the checkpoint and workload.

Greedy drafts use `treespark.gpu_tree_expand=true` by default. Parents at
one depth share a batched Markov projection. `treespark.beam_width` (default
`8`, range `1`–`64`) caps how many parents are expanded at the next depth;
`max_children` still limits the siblings at each parent. A narrower beam can
change the proposed paths and acceptance rate, not the target verification
rule. Set `gpu_tree_expand=false` for the original host best-first search.
Probabilistic drafting always uses the host path, even at zero temperature.

## Current support

The tree path uses Model Runner V2 and continuous batching on one CUDA device.
The example above selects synchronous scheduling. The target must be Qwen3 with
FlexAttention. The draft uses the native DSpark checkpoint loader. Greedy
requests walk the target's preferred path. Stochastic verification uses recursive
rejection; probabilistic drafting uses ordered without-replacement sibling
proposals, while greedy drafting uses deterministic proposals. Sampling
parameters and logprobs use the target sampler's logits processing.
Structured-output requests currently use ordinary target decoding.

The current source changes implement model compilation, target piecewise graphs,
and full target/draft graph execution, including direct and generic FlexAttention
block-mask builders. These paths are **implemented, awaiting server validation**;
the earlier eager benchmark is not evidence for their correctness or performance.
Tree inputs, draft outputs and both partial/full generic block lists use
persistent storage that is refreshed before replay. Greedy GPU expansion is part
of the draft forward graph under FULL replay (the same operations run eagerly
without it). Publishing reads one packed batch of counts, tokens, parents and
depths back to the host. Host fallback expansion, verification and accepted-path
cache commit remain outside the *forward* graphs.
Generic mask construction also remains outside the graphs and adds persistent-buffer
memory; measure its startup and steady-state costs separately.

For a single GPU, a synchronous runner configured with `max_num_seqs=1`, full
CUDA graphs and one target FlexAttention KV group, `treespark.commit_kv_cudagraph`
can opt in to a **separate** accepted-path KV copy graph. In the offline benchmark,
use `--execution full --batch-size 1 --commit-kv-cudagraph`. The default is off.
Identity rows are skipped, regardless of this switch. With compatible NVIDIA
CUDA tensors, up to 16 moved rows use a single cross-layer KV kernel and a
separate batched hidden-state kernel. Each snapshots its sources before writing;
other layouts use the PyTorch reference operations. The KV graph is recorded
per **moved** length (up to 7 or the configured depth/node cap, whichever is
smaller) and uses the current rows and slot mapping. Unsupported sizes or
bindings fall back to eager commit. A pure chain should have zero KV replays.
Graph recording still costs extra startup time and GPU memory.
`get_model_runner_execution_state` reports
`treespark_commit_kv` (`null` or captured lengths and a cumulative replay count).
For an output, trace and throughput comparison, see
[the KV commit A/B walkthrough](treespark_profiling.zh-CN.md#8-kv-commit-ab).

Tree proposals now honor `draft_sample_method` (`greedy` or `probabilistic`) and
`dspark_draft_topk`. This implementation is also awaiting server validation.
The top-k option restricts the Markov projection to candidates selected from
the base logits; expansion and verification retain the resulting proposal
distribution. It is distinct from the target request's `SamplingParams.top_k`.

Async scheduling is also **implemented, awaiting server validation**. The worker
keeps each request's tree while the scheduler reserves a node budget. Unused
slots are rejected without counting them as proposed nodes. Empty trees still
produce an ordinary target token. Structured-output requests continue to use
ordinary target decoding, including in mixed batches; this is not tree support
for grammar constraints. Host tree construction and verification
still synchronize, so enabling async scheduling is not a speedup claim.

Thinking token budgets and returned sampling masks are also **implemented,
awaiting server validation**. Budget enforcement reads each candidate's own
ancestor tokens, including multi-token reasoning markers, and updates the
marker cache only from committed history. Set the usual `reasoning_parser` or
`reasoning_config` and request `SamplingParams(thinking_token_budget=...)`.
These requests now remain eligible for tree proposals.

For sampling masks, set `return_sampling_mask=True` and
`logprobs_mode="processed_logprobs"` on `LLM`, with request `temperature > 0`
and `top_k > 0`, as required by native vLLM. Each returned mask describes the
processed target distribution at the corresponding emitted token's accepted
path position. Rejected sibling rows and unused speculative slots do not
contribute masks. This does not enable trace replay, which remains excluded.

Parallel execution, KV
transfer, LoRA, watermarking, and native chain
adaptive verification in combination with TreeSpark are outside the current
support matrix. Removing the `treespark` object selects native DSpark.
The current tree proposer and verification walk synchronize with the host.
Measure end-to-end latency and throughput before using the tree path for
performance-sensitive workloads.

The [DSpark parity ledger](treespark_parity.md) tracks the complete integration
objective and the capabilities still requiring implementation or verification.

## Compile and graph execution validation

The standalone validator and benchmark accept `--execution`:

| Value | Model compilation | Target graph | Draft graph |
| --- | --- | --- | --- |
| `eager` (default) | Off | Off | Off |
| `compile` | `VLLM_COMPILE` | Off | Off |
| `piecewise` | `VLLM_COMPILE` | Piecewise | Off |
| `full` | `VLLM_COMPILE` | Full decode, piecewise prefill | Full when the draft backend supports it |

All four settings keep target FlexAttention and default to synchronous
scheduling. Add `--async-scheduling` to opt into the async validation path;
use it for both the eager reference and optimized run. Native benchmark modes
retain their existing execution settings. Use a new result
directory per execution mode. The validator's `--reference-dir` can point to
the eager validator output to compare the same algorithm across execution
modes, in addition to the target-only comparisons. `--respect-eos` and
`--max-tokens 1` exercise stopping and short output limits; short runs do not
establish tree or graph coverage. `--max-nodes`, `--max-children` and `--theta`
select the tree policy without changing its execution mode.

Use `--sampling-mask` to check masks and processed logprobs with the deterministic
top-k=1 target control. Use `--thinking-budget 0` or `--thinking-budget 8` to
validate Qwen3's forced reasoning end marker with active tree proposals. Both
options can be combined and used with `--async-scheduling`. Keep the default
64-token limit for these checks; a one-token run cannot demonstrate tree
activity. The separate real-model sampling-mask regression uses a nontrivial
top-k/top-p support and compares mask-on and mask-off TreeSpark outputs.

Use `--generic-attention` to validate the generic FlexAttention path with
16-token cache pages and 32-token attention KV blocks. Apply it to both the
eager reference and optimized run; an eager direct-mask result is not a matched
generic-mask control. Confirm that the worker selected FlexAttention for both
target and draft before counting both paths as covered. In the recorded
`attention_builders`, both target (`draft=false`) and draft (`draft=true`)
entries must show `direct_build=false`, `cache_block_size=16` and
`kv_block_size=32`; the backend name alone does not distinguish direct and
generic construction. The equivalent explicit `LLM` settings include:

```python
from vllm import LLM

llm = LLM(
    model="/path/to/Qwen3-4B",
    dtype="bfloat16",
    enforce_eager=False,
    async_scheduling=False,
    block_size=16,
    attention_config={
        "backend": "FLEX_ATTENTION",
        "flex_attn_kv_block_size": 32,
    },
    compilation_config={
        "mode": "VLLM_COMPILE",
        "cudagraph_mode": "FULL_AND_PIECEWISE",
    },
    max_model_len=512,
    max_num_seqs=2,
    max_num_batched_tokens=128,
    speculative_config={
        "method": "dspark",
        "model": "/path/to/dspark_qwen3_4b_block7",
        "num_speculative_tokens": 7,
        "attention_backend": "FLEX_ATTENTION",
        "treespark": {"max_nodes": 16, "max_children": 3, "theta": 0.0},
    },
)
```

These settings select the path; successful loading alone is not the correctness
or replay check. Keep the matching eager reference, output/logprob comparisons,
speculation metrics and a real-request replay trace.

Inspect worker-resolved state as well as the requested settings. The benchmark
records worker configuration and compilation counters after loading and after
each pass, outside the timed section. Captured graphs alone do not prove replay
on actual requests: use a separate short profiling run to verify replay, and
measure performance again without profiling. The
[Chinese profiling guide](treespark_profiling.zh-CN.md) includes server commands.

For a matched comparison with `benchmarks/benchmark_treespark.py`, run
`--execution full --modes dspark chain7 adapt0.05 --draft-sample-method greedy`
with `--no-gpu-tree-expand` and again with `--gpu-tree-expand --beam-width 8`.
Use separate output directories; keep the corpus, KV commit option, batch size,
warmup and repeats identical. Compare accepted tokens **and** verified nodes per
round alongside tokens/s. Profile separate runs: a shorter `treespark.publish`
range alone does not measure the work moved into the draft graph.

## Correctness checks

With a CUDA build of this checkout and its test dependencies, run:

```bash
.venv/bin/python -m pytest -q tests/v1/spec_decode/test_treespark.py
.venv/bin/python -m pytest -q tests/v1/core/test_async_scheduler.py
.venv/bin/python -m pytest -q \
  tests/kernels/test_flex_attention.py::test_flex_full_graph_replay_refreshes_context_and_tree_mask \
  tests/kernels/test_flex_attention.py::test_flex_generic_full_graph_refreshes_partial_and_full_block_lists \
  tests/kernels/test_flex_attention.py::test_flex_attention_request_count_changes_reuse_compiled_graph
VLLM_USE_V2_MODEL_RUNNER=1 .venv/bin/python -m pytest -q \
  tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py \
  -k treespark
```

The FlexAttention selection contains six direct/generic tree, causal and
noncausal replay cases, one full/partial-block transition case, and two
request-count-change cases. Skipped GPU cases do not establish coverage.
The end-to-end tests load the Qwen3 target and DSpark draft weights. They check
target-only output and logprobs, actual tree activity, async unused/empty node
reservations, and mixed grammar requests. Empty-tree and top-k-1 cases have
different node-count expectations from the default wide-tree case.

For local checkpoints, a standalone comparison uses the installed runtime
without the pytest dependencies:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  .venv/bin/python -P -u \
  examples/features/speculative_decoding/treespark_validate.py \
  --target /path/to/Qwen3-4B \
  --draft /path/to/dspark_qwen3_4b_block7 \
  --output-dir /path/to/new-validation-results
```

Run from the repository root using the Python interpreter in your vLLM
environment. The output directory must be new. The script runs target-only,
native DSpark and TreeSpark sequentially in separate processes, using local
weights, Runner V2, BF16, eager execution, synchronous scheduling and
FlexAttention. Each mode generates 64 tokens for four prompts with greedy
sampling and then with temperature 0.8 and top-k 1. Prefix caching is disabled.

The script requires exact token agreement and checks sampled-token raw
logprobs with absolute tolerance 0.1 (configurable with `--logprob-atol`). It
also checks that speculation accepts tokens and that TreeSpark verifies more
nodes per round than the draft depth. JSON files preserve outputs, top
logprobs, engine options and per-case metrics; `comparison.json` records the
first token divergence per request and any logprob mismatches before it.
Exit code zero means all of these checks passed. A mismatch needs investigation:
BF16 numerical differences can change near-tied argmax decisions as well as
implementation errors.

Top-k 1 makes the target distribution deterministic while exercising the
stochastic tree verifier. Passing this case does not establish general
stochastic distribution correctness. This script is not a performance
benchmark; benchmark separately after correctness checks pass, with warmup
and repeated measurements.

## Performance against the original reproduction

`benchmarks/benchmark_treespark.py` directly measures generation performance;
it does not run or require the correctness script. It reads the six local
JSONL files (`gsm8k`, `math500`, `humaneval`, `mbpp`, `mt-bench`, `alpaca`),
selects indices 8 through 24 in each, and uses `turns[0]` with the target chat
template and thinking disabled. Defaults match the original 102-prompt,
temperature-zero, BF16, 150-new-token reproduction.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  .venv/bin/python -P -u benchmarks/benchmark_treespark.py \
  --target /path/to/TreeSpark/checkpoints/Qwen3-4B \
  --draft /path/to/TreeSpark/checkpoints/dspark_qwen3_4b_block7 \
  --data-dir /path/to/TreeSpark/eval_datasets \
  --legacy-run /path/to/TreeSpark/runs/speed_bf16_formal_20261023_170447 \
  --output /path/to/new-performance-results
```

The command runs seven modes sequentially, with one model instance at a
time. Each loads once, runs one untimed corpus pass, then measures three
passes. By default, `ar` and `dspark` use the same FlexAttention, eager,
synchronous configuration as the tree comparison. `chain7` uses
TreeSpark with seven nodes and one child; `adapt0.02` and `adapt0.05` use
64 nodes, eight children, and the original calibration constants. This
distinguishes the original single-branch control from native DSpark.
`native_ar` and `native_dspark` retain vLLM's default attention, compilation
and scheduling options, within Runner V2, as deployment baselines. All
modes disable prefix caching and use the same weights and request limits.
Use `--modes` to select modes, `--repeats` to change measured passes, or
`--warmup` to change untimed corpus passes.

The default batch size is one, sending requests sequentially as in the old
reproduction. Timing includes template rendering, tokenization, generation
and output collection, excluding model loading, warmup, file writes and
metric snapshots. It uses actual output token counts with normal EOS
stopping and a strict 150-token cap. The old generator could emit extra
tokens in its final speculative round; its timing also lacked uniform
warmup and used a different software environment. Ratios against historical
results therefore measure the overall migration, including caching and
runtime differences, rather than an isolated TreeSpark algorithm change.
They are emitted only when the historical manifest matches the sample
range and output budget, and batch size is one. Keep historical and new
raw counts when reporting results.

`summary.md` and `summary.json` report median throughput, median elapsed
time, and throughput ratios against matched DSpark, default DSpark, the
vLLM single-branch control, and the historical matching arm. Each mode's
JSON includes all measured and warmup passes, input-token hashes, versions,
engine options, actual output counts and speculation counters. Measured
outputs are also saved. `accepted/round` excludes the bonus token and must
not be equated to the original prompt-averaged tau. Model initialization
failures are marked and excluded; the other modes continue and the final
exit code is nonzero. Token disagreement does not gate this benchmark.

For a separate queued-throughput run, set `--batch-size 16` and choose a
new output directory. All 102 requests are submitted together with at most
16 active; historical single-request ratios are then omitted. These rates
must not be presented as the single-request migration comparison. The
current tree path's host synchronization remains part of the measured cost.
The default benchmark uses eager execution. A compilation/graph experiment
must explicitly select its execution and pass correctness and runtime
verification. Async experiments additionally select `--async-scheduling` and
require their own matched eager baseline, lifecycle checks and performance
measurements.

For short, annotated CPU/GPU traces of matched DSpark, the tree chain and
adaptive trees, see the [TreeSpark profiling guide (Chinese)](treespark_profiling.zh-CN.md).
The benchmark supports `--profile torch` or `--profile cuda`, with
`--profile-requests`, `--profile-delay` and `--profile-steps` controlling a
separate diagnostic session after warmup. Runs with profiling enabled are
diagnostic; repeat without `--profile` to report performance.
