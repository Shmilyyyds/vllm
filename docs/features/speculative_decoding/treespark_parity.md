# TreeSpark integration and DSpark parity

This is the implementation and verification ledger for bringing TreeSpark to
feature parity with native DSpark in this checkout. It is not a declaration
that the features below already work. The initial source audit used commit
`313609657c` on November 16, 2026; no GPU tests were run as part of that audit.
See [TreeSpark](treespark.md) for the documented runnable configuration.

The objective includes native DSpark's supported model, execution, sampling,
serving and distributed configurations. Compilation and CUDA Graphs are the
first workstream, not the completion criterion. A configuration that silently
disables tree proposals or always falls back to ordinary decoding does not
establish tree support. Combinations already rejected by native DSpark remain
subject to those native restrictions.

**Current scope (November 16, 2026):** the user has deferred expansion to other
models. Active implementation and server validation focus on the existing
Qwen3-4B target and DSpark block7 draft. Other model-family rows below are an
inventory of deferred gaps; they are not part of the current implementation
plan and are not claimed as supported.

## Evidence and completion rules

- **Implemented** below means that a source path exists, not that this audit
  executed it. A registered architecture alone is weaker evidence than an
  end-to-end model test.
- **Gap** means that TreeSpark explicitly rejects a native capability or that
  its execution contract has a known incompatibility.
- **Partial** means some tree implementation exists but its scope or evidence
  does not establish parity.
- **Unverified** means the native baseline or TreeSpark combination needs a
  direct experiment. Do not turn this into either a support claim or a
  permanent exclusion without evidence.

For each row, retain the native control configuration, tree configuration,
checkpoint revision, hardware, effective worker configuration, test command,
output or distribution comparison, and performance result. Mark a row complete
only after testing its supported scope. An error-free startup, static check,
configuration test or single-request benchmark cannot establish broad parity.

## Capability matrix at the audit baseline

Source references in the last column are relative to the repository root.

| Capability | Native DSpark evidence and limits | TreeSpark baseline and required work | Source or existing test |
| --- | --- | --- | --- |
| Model runner | Implemented in GPU Model Runner V2; V1 explicitly rejects DSpark. | Same V2 requirement is appropriate; V1 is not a parity gap. | `vllm/config/vllm.py`, `_get_v1_model_runner_unsupported_features` |
| Qwen3 target and standard draft | Real Qwen3 DSpark end-to-end tests exist, including an FP8 target. | Partial: Qwen3 BF16 tree tests cover greedy and point-mass stochastic output. Expand execution modes, workloads and quantized targets. | `tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py` |
| Other target/draft architectures | Registry and configuration support Qwen3-Omni, Gemma4, DeepSeek-V4/V4.1, MiniMax-M3, Kimi-K3 and MuseSpark draft families. Gemma4 and Qwen3.6 have end-to-end regression configurations. Registration does not prove every workload. | Gap: target model type is restricted to `qwen3`. Adapt target hidden-state contracts, positional semantics and cache state per supported family; test the native control first. | `vllm/model_executor/models/registry.py`, `vllm/config/speculative.py`, DSpark end-to-end test |
| Checkpoint formats and query layouts | Both anchor-as-first-prediction and speculators fill-in layouts are implemented; draft width, target layers and reduced vocabularies come from checkpoint configuration. | Partial: native loader and query preparation are reused. Verify tree depth, anchor position, output transforms, vocabulary remapping and retained proposal probabilities for both layouts. | `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`, `utils.py` |
| Model compilation | Target and draft model implementations have compilation integration; the loader uses the `dspark_head` model tag. | Gap: TreeSpark requires eager execution. Enable and verify compilation separately from graph replay, including dynamic tree sizes and compile-cache reuse. | `vllm/config/vllm.py`, `vllm/model_executor/models/qwen3.py`, `qwen3_dflash.py`, DSpark `utils.py` |
| Target and draft CUDA Graphs | V2 target graph manager and DFlash-derived full draft graph capture/replay exist. Supported modes depend on the selected backend. | Gap: stable tree positions, mask metadata and draft output buffers are required. Verify actual replay, current inputs and safe fallback for unsupported batches. | `vllm/v1/worker/gpu/cudagraph_utils.py`, `model_runner.py`, `spec_decode/dflash/cudagraph.py` |
| Async scheduling | V2 may enable async scheduling when the executor and other options allow it. | Gap: TreeSpark forces synchronous scheduling and publishes host-side tree proposals. Introduce a correct request/step ownership and publication protocol before removing the restriction. | `vllm/config/vllm.py`, `vllm/v1/core/sched/async_scheduler.py`, TreeSpark `publish` |
| Target attention and cache layouts | Native backend selection supports architecture-specific attention; there are DSpark noncausal sparse-MLA tests. Draft backend can differ from target backend. | Gap: target requires full FlexAttention and cache commit assumes its tensor layout. Add tree visibility and accepted-path commit for each native-supported cache/backend combination, including sliding or compressed state where applicable. | `vllm/v1/worker/gpu/model_runner.py`, TreeSpark `commit`, `tests/v1/attention/test_dspark_noncausal_sparse_mla.py` |
| Platform coverage | CUDA model tests exist. ROCm DSpark-related model/kernel tests and CI entries also exist; architecture and hardware support must be checked individually. Generic vLLM platform support is insufficient evidence. | Gap for any demonstrated non-CUDA native configuration: TreeSpark explicitly requires CUDA. Inventory and run native controls before implementing the corresponding tree backend. | `vllm/config/vllm.py`, `.buildkite/test_areas/spec_decode.yaml`, `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` |
| Continuous batching, chunked prefill, prefix caching and preemption | Shared V2/scheduler paths exist; Kimi-K3 has a DSpark prefix-cache regression. | Partial: tree batching and prefill handling exist. Test mixed prefill/decode, reuse of request slots, cache hits, preemption/resumption, cancellation and EOS with active tree verification. | `vllm/v1/core/sched/scheduler.py`, `tests/models/kimi_k3/test_prefix_cache.py` |
| TP, PP and DP | DSpark loader builds draft parallel configuration; V2 has PP and DP execution paths. A TP2 Qwen3 watermark evaluation configuration exists. Not every combination is valid; V2 rejects external-launcher PP. | Gap: TreeSpark rejects all sizes above one. Distribute tree metadata, sampling state and accepted-path cache updates consistently, and validate each native-supported topology. | DSpark `utils.py`, V2 `model_runner.py`, `tests/evals/gsm8k/configs/Qwen3-4B-FP8-DSpark-watermark-TP2.yaml` |
| Context parallelism | DFlash-derived draft path distinguishes replicated attention from DCP-sharded MLA. Tests cover configuration and metadata. DeepSeek-V4.1 PCP accepts only fixed-length DSpark, not adaptive verification. | Gap: PCP and DCP are rejected. Preserve ownership of accepted cache rows, gather/broadcast tree decisions and respect native model restrictions. | `tests/v1/worker/test_dspark_utils.py`, `tests/v1/attention/test_mla_noncausal.py`, `tests/models/test_deepseek_v41_pcp.py` |
| MoE, expert balancing and microbatching | Architecture-dependent EPLB is implemented; DeepSeek-V4 and V4.1 do not have identical draft EPLB support. Shared V2 microbatch paths have their own restrictions. | Gap or unverified by combination: single-device/full-attention restriction excludes the relevant targets, and TreeSpark rejects microbatching. Validate native controls before adapting tree metadata and cache commit. | DSpark `_get_dspark_parallel_config`, `tests/distributed/test_eplb_spec_decode.py`, `vllm/v1/worker/gpu/ubatch_utils.py` |
| Greedy/probabilistic sampling, penalties and logprobs | Native sampler, sequential Markov draft sampler and rejection sampler are implemented. | Partial: tree rejection, ancestor-aware penalties/bad words and logprob extraction exist. Cover non-degenerate stochastic distributions, seeds, mixed sampling parameters, all supported logprob modes and requested token IDs. | TreeSpark `verify`, `vllm/v1/worker/gpu/sample/sampler.py`, `penalties.py`, `bad_words.py` |
| Structured output and thinking budgets | Native scheduler trims speculative candidates; the target worker has structured-output and thinking-budget paths. | Gap: these TreeSpark requests discard drafts and use ordinary target decoding. Add ancestor-specific grammar and budget state; prove constraints and actual tree activity together. | `vllm/v1/core/sched/scheduler.py`, `update_draft_token_ids`; `sample/thinking_budget.py` |
| Draft policy and verification modes | Native options include greedy/probabilistic proposals and standard, block, synthetic or FLy verification, subject to their configuration restrictions. | Gap: TreeSpark has its own temperature-driven proposal policy and rejects nonstandard rejection methods. Define tree equivalents that honor the requested semantics, including the deliberately lossy/diagnostic nature of FLy/synthetic modes. | `vllm/config/speculative.py`, DSpark `_sample_logits`, TreeSpark `tree.py`, `_validate_treespark` |
| Draft top-k projection | Implemented and tested for Qwen3 and Qwen3-Omni; configuration rejects other draft architectures. | Gap: TreeSpark rejects `dspark_draft_topk`. Apply the same truncated proposal distribution consistently during expansion and recursive rejection. | `tests/v1/spec_decode/test_dspark_topk.py`, DSpark `_sample_sequential_topk` |
| Adaptive verification and dynamic speculation | DSpark has confidence-head/online-estimator adaptive verification. It requires full graphs and excludes certain combinations. Dynamic-K shared code exists, but its documentation names Eagle/Eagle3/DFlash as tested; native DSpark dynamic-K needs a direct control. | Gap: both options are rejected. Map tree ancestry and node budgets to the requested policy; TreeSpark's existing threshold ladder alone is not native-option parity. | `docs/features/speculative_decoding/adaptive_verification.md`, `dynamic_speculative_decoding.md`, `_validate_treespark` |
| Quantization and draft-specific load settings | FP8/NVFP4 model regression configurations exist; DSpark loader preserves draft quantization, load settings and optional KV-cache dtype. | Partial/unverified: loader is reused, but target backend and accepted-path commit must support the concrete quantized layout and scales. Test target and draft precision independently. | DSpark `utils.py`, `tests/quantization/test_modelopt.py`, DSpark end-to-end test |
| Watermarking | DSpark has draft watermark sampling and reduced-vocabulary tests; native config requires probabilistic drafting and standard rejection. | Gap: explicitly rejected. Preserve watermark history and proposal/target probability semantics on each candidate path. | `tests/watermarking/test_watermarking.py`, DSpark `_sample_logits`, `_check_supports_watermarking` |
| LoRA, KV transfer and fast-prefill cache sharing | V2 integration points exist, but this audit did not prove native DSpark support for every adapter/connector/model combination. Adaptive verification explicitly excludes LoRA. | Gap for supported controls: all are explicitly rejected by TreeSpark. Establish native supported combinations, then update per-node adapter mapping and cache/connector publication after accepted-path commit. | V2 `model_runner.py`, `kv_connector.py`, `lora_utils.py`, `_validate_treespark` |
| Custom logits processors, auxiliary outputs, trace replay and sampling masks | V2 has implementation paths and configuration checks, not an unconditional DSpark compatibility guarantee. Sampling-distribution replay requires fixed verification boundaries. | Gap for supported controls: TreeSpark rejects them. Provide ancestor-aware history and accepted-row output mappings; retain native invalid-combination checks. | `_validate_treespark`, `_verify_sampling_replay_config`, V2 sampler and runner |
| Batch-sharded sampling/local argmax | Shared draft sampling and DSpark hooks exist with explicit restrictions for PCP, watermarking and model-specific kernels. | Unverified: tree verification consumes request-indexed logits and must not assume a full unsharded batch. Validate native combinations and map tree metadata to local/gathered rows. | `spec_decode/speculator.py`, DSpark `supports_batch_sharded_draft_logits`, `sample/batch_shard.py` |
| Serving lifecycle and observability | Native V2 owns request lifecycle, metrics, weight reload and cache reset. | Partial/unverified: tree dictionaries and retained probabilities must follow abort, finish, reload, sleep/wake and slot reuse. Report tree node counts separately from accepted chain depth and effective graph execution. | TreeSpark `trees`, V2 `model_runner.py`, scheduler, `benchmarks/benchmark_treespark.py` |

## Implementation sequence

### Current implementation checkpoint (November 16, 2026)

The working changes remove the eager-only configuration check and add persistent
target tree positions/masks, separate target/draft metadata builders, variable
tree-size graph dispatch, and persistent draft logits. The validation and
benchmark scripts expose `eager`, `compile`, `piecewise` and `full` execution
settings. Shared FlexAttention FULL-graph handling also refreshes padded query
rows and retains block-index capacity across context growth; draft capture
supplies the CPU sequence-length bound required by that backend.

The generic paged-KV FlexAttention path now retains both partial and full KV
block indices and counts in persistent storage, with fixed column capacity,
stable row strides and a sentinel. It rebuilds the mask outside the captured
forward and copies current lists before replay. The target/draft generic FULL
restriction has been removed with this implementation. Host tree expansion,
verification, accepted-path cache commit and generic mask construction remain
outside the captured model forwards.

The baseline matrix above is historical. The following source changes are
**implemented, awaiting server validation**, not completed capability rows:

| Workstream | Current implementation | Remaining evidence |
| --- | --- | --- |
| Compilation and target/draft graphs | Persistent inputs/outputs, variable tree-size dispatch, direct and generic paged-KV FlexAttention FULL masks. | Real-model output/logprob comparisons, actual replay, bounded recompilation, memory and unprofiled performance. |
| Draft proposal policy | Tree expansion honors native `greedy` and `probabilistic` drafting choices. | Native-policy controls, non-degenerate stochastic validation and model evaluation. |
| Draft top-k projection | Tree conditionals use the selected base-logit candidates for Markov projection and retained proposal probabilities. | Real checkpoint tests with/without top-k, reduced vocabulary where supported, and general stochastic validation. |
| Async scheduling | Request-owned trees on the single-device worker; reserved slots are separated from valid nodes for verification, rollback and metrics. Empty trees emit an ordinary target token. | Real async overlap, empty and partially used reservations, cancellation/preemption/reuse, mixed constrained requests, output limits, and direct/generic graph execution. |
| Thinking token budgets | Marker scans follow each node's ancestor rows; committed-history caches exclude speculative branches. Budgeted requests remain eligible for tree proposals. | CUDA kernel branch isolation and multi-token marker tests, real Qwen3 budget enforcement with nonzero tree activity, and target/native controls in eager and full/async execution. |
| Sampling masks | The shared support-compaction kernel accepts a row map; TreeSpark supplies accepted-path rows and request boundaries while retaining native validation. | Noncontiguous rows, unfinished prefill, compact/bitmask fallback, real target-support/logprob agreement, output truncation and async delivery. |
| Qwen3 draft vocabulary | Full draft outputs are restricted to the target's logical vocabulary before candidate top-k and probability normalization; reduced vocabularies retain their target ID mapping. | Four new CPU cases passed for proposal/verification/mapping behavior; real padded/reduced checkpoint validation remains outstanding. |

The scripts still default to synchronous scheduling. The server sequence now
includes separate `--async-scheduling` groups; their eager references use the
same scheduling setting. Structured-output requests use ordinary target decoding
even in mixed async batches; thinking budgets now have an ancestor-aware tree
path. Host synchronization
remains in tree construction and verification. Remaining baseline gaps stay
open unless a later implementation and its verification are recorded.

The deferred architecture audit found that Qwen3-Omni's native draft reuses Qwen3's
DSpark model, but the target uses multidimensional M-RoPE positions while the
draft requires logical one-dimensional positions. The current tree target
buffers only handle the latter. Stable multidimensional target buffers and
per-request position corrections are required before relaxing the model guard.
Gemma4 additionally needs tree-aware sliding/relative windows, shared KV and
attention softcap support, which the present FlexAttention path does not supply.
Qwen3.6's hybrid recurrent layers need independent branch states and accepted
state commit. These remain implementation gaps, not merely missing tests.

Checkpoint fill-in query preparation is already inherited from native DSpark;
reduced-vocabulary remapping and model-specific output transforms also have
source paths. This does not establish compatibility with those models' target
attention/cache contracts. Native DeepSeek-V4.1 AMD fused sequential drafting
cannot directly generate tree siblings. A CPU model class that only raises
`NotImplementedError` is not a demonstrated native capability to match.

Local checks cover Python syntax, Ruff diagnostics, 96 benchmark option
comparisons against the baseline, 128 additional policy/top-k/async/generic
option combinations, all four summary modes, and validator comparison/error
reporting with synthetic records, including empty-tree and top-k=1 coverage.
The exact CPU-only algorithm
selection finished with 10 passed and 5 deselected; dependency-blocked checks
and the complete suite are not reported as passed. One additional independent
CPU coordinate test passed after that selection. No CUDA, real-model
correctness, replay, accuracy or performance
result is available from this Windows environment. The user will synchronize
through Git and run the
[server verification sequence](treespark_profiling.zh-CN.md#7-编译与-cuda-graph-接入后的服务器验收)
in the existing Conda environment.

The follow-up Qwen3 vocabulary selection completed with `4 passed, 26
deselected`. Syntax checks covered all 13 modified Python files. Synthetic
validator checks covered valid and invalid masks, nonfinite logprob handling,
budget marker positions and rejection of runs without required tree activity.
The new sampling-mask and thinking-budget CUDA tests and real-model regressions
have not run locally. A dependency failure during test collection does not count
as an executed regression test.

### Remaining work order

1. Establish the native controls and extend existing real-model tree tests.
   Save the configuration and results before implementation changes.
2. Validate the implemented model compilation with graphs explicitly off, then
   target piecewise graphs, using the models' existing compilation hooks.
3. Validate persistent tree inputs/draft outputs, tree-aware capture,
   variable-size dispatch and full target/draft replay for both direct and
   generic FlexAttention. Keep host tree construction outside the graph until
   it has its own verified replacement.
4. Verify the existing Qwen3 checkpoint, target attention and accepted-path cache
   contracts. Expansion to other model families is deferred by user request.
5. Validate async proposal publication and request lifecycle ownership. Test
   continuous batching, prefix-cache hits, cancellation and slot reuse under
   real overlap rather than only synchronous single-request execution.
6. Add path-dependent serving features: structured output, thinking budgets,
   watermarking, custom processors and requested auxiliary outputs. Add native
   verification options with explicit tree semantics, and validate the
   implemented draft-policy and top-k paths.
7. Add native-supported distributed topologies and their attention/cache
   layouts, then adapter/connector and platform combinations. Use matching
   multi-GPU or platform hardware; a single RTX 4090 cannot verify these rows.
8. Run the full parity matrix and existing native regressions. Resolve every
   unknown using a native control and a corresponding tree test. Update the
   runnable support documentation from verified results.

These milestones do not reduce the objective. Work may be reviewed in smaller
changes, but completion requires the entire supported native capability set.

## Verification requirements

- Compare tree eager and optimized execution with identical model, data,
  sampling and scheduling settings. Keep target-only/native DSpark controls.
- Replay consecutive trees with the same shape but different parents, and
  different valid sizes within the same capture bucket. Exercise stale-output
  prevention, padding, cache-block boundaries and retained stochastic proposal
  probabilities.
- Check both direct and generic block-mask builders. Exercise partial blocks
  becoming full or unused and back again, physical-page remapping, changing
  request counts, and nonempty trees with padded query rows.
- Cover multiple requests, mixed prefill/decode, zero speculative tokens,
  partial acceptance, output caps, EOS, cancellation, preemption and slot reuse.
- For constrained requests, assert both constraint correctness and nonzero tree
  verification. Ordinary-decoding fallback is not proof of parity.
- Verify real steady-state graph replay and bounded recompilation. Capture
  performed only by startup memory profiling does not prove replay.
- Preserve the existing exactness/tolerance rules. Point-mass stochastic tests
  do not establish general probabilistic sampling correctness. Model- and
  sampling-affecting changes also require model evaluations.
- Measure performance without profiling: identical 102-request workload,
  maximum 150 new tokens, batch size 1, warmup and three measured repeats.
  Report every pass, actual output counts, acceptance, nodes, effective
  target/draft execution modes, fallback frequency, startup time and memory.
  Add concurrency and distributed measurements for the corresponding rows.

Existing entry points to extend and run on a compatible installed CUDA checkout:

```bash
.venv/bin/python -m pytest -q tests/v1/spec_decode/test_treespark.py
.venv/bin/python -m pytest -q tests/v1/core/test_async_scheduler.py
.venv/bin/python -m pytest -q \
  tests/kernels/test_flex_attention.py::test_flex_full_graph_replay_refreshes_context_and_tree_mask \
  tests/kernels/test_flex_attention.py::test_flex_generic_full_graph_refreshes_partial_and_full_block_lists \
  tests/kernels/test_flex_attention.py::test_flex_attention_request_count_changes_reuse_compiled_graph
VLLM_USE_V2_MODEL_RUNNER=1 .venv/bin/python -m pytest -q \
  tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py -k treespark
.venv/bin/python -m pytest -q tests/v1/spec_decode/test_dspark_topk.py
.venv/bin/python -m pytest -q tests/v1/worker/test_dspark_utils.py
.venv/bin/python -m pytest -q tests/v1/cudagraph/test_cudagraph_manager.py
```

These are entry points, not a claim that their baseline contents cover all rows.
The selected FlexAttention tests contain six direct/generic tree/causal/noncausal
cases, one partial/full-block transition case and two request-count-change cases.
All nine require actual GPU execution; a platform/version skip is not a pass.
For local checkpoints, use the validator's `--generic-attention` for both the
eager reference and optimized run. Verify its recorded `attention_builders`
for both target and draft: `direct_build=false`, `cache_block_size=16`,
`kv_block_size=32`. A FlexAttention backend name alone does not establish
generic construction. The explicit `LLM` configuration is in
[TreeSpark execution validation](treespark.md#compile-and-graph-execution-validation).
The native DSpark end-to-end file also contains model accuracy/acceptance tests
whose checkpoint and GPU-memory requirements differ. Use the existing server
Conda interpreter when running in that environment. Changes to shared code must
retain native regression coverage and update the relevant CI dependency lists.
