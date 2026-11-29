# 在 RTX 4090 上定位 TreeSpark 性能开销

`benchmarks/benchmark_treespark.py --profile torch` 或 `--profile cuda`
可以在真实请求预热后，额外采集一段短时间线。默认不启用分析。
先比较统一配置的 `dspark`、`chain7`、`adapt0.05`：前两者每轮都是
7 个候选节点，便于定位树执行路径增加的工作；第三个用于观察多分支的成本。

两种分析方式任选一种先跑。如果服务器已安装 `nsys`，优先使用第二种。
本指南面向已有的 NVIDIA/CUDA 环境，尚未代表这些命令已经在你的服务器验证。

## 1. 把诊断代码同步到服务器

下面所有命令都在 **Linux 服务器、已集成 TreeSpark 的 vLLM 仓库根目录**
运行，使用 Bash。这个目录不是存放旧实验的 `/NVME2/liangyy/TreeSpark`。

已通过 Git 同步本项目时，在服务器当前跟踪分支执行：

```bash
git status --short
git pull --ff-only
```

本地修改须先提交并推送，服务器才能拉取。如果拉取报告本地修改冲突或分支
分叉，先处理具体差异，不要强制覆盖或重置仓库。无需重复应用旧补丁。

设置当前 vLLM 环境和模型路径：

```bash
set +e
set +u
set -o pipefail
PY=/NVME2/liangyy/envs/treespark_vllm/bin/python
ASSETS=/NVME2/liangyy/TreeSpark
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

"$PY" -P -c 'import vllm, torch; print("vllm:", vllm.__file__); print("torch:", torch.__version__); print("GPU:", torch.cuda.get_device_name())'
"$PY" -P benchmarks/benchmark_treespark.py --help
```

`PY` 应指向此前成功跑 benchmark 的 vLLM 环境；若环境位置不同，只修改这一行。
输出中的 `vllm` 路径必须是刚更新的仓库，帮助信息应出现 `--profile`。
这里的命令供交互式终端使用，不启用 `set -e`，避免测速报错时整个终端退出。
`pipefail` 保留经 `tee` 保存日志后的失败状态。任一步失败都先处理日志中的错误，
再运行后续步骤。

## 2. 用 PyTorch Profiler 先采集

不需要先安装 Nsight。每种模式单独启动，先用 6 条请求做短诊断：

```bash
RUN_ROOT="$(mktemp -d "$ASSETS/runs/profile_torch_XXXXXXXX")"
printf '结果目录：%s\n' "$RUN_ROOT"

for mode in dspark chain7 adapt0.05; do
  "$PY" -P -u benchmarks/benchmark_treespark.py \
    --target "$ASSETS/checkpoints/Qwen3-4B" \
    --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
    --data-dir "$ASSETS/eval_datasets" \
    --modes "$mode" \
    --skip 8 --per-dataset 1 --max-new-tokens 150 \
    --batch-size 1 --warmup 1 --repeats 1 \
    --profile torch --profile-requests 1 \
    --profile-delay 2 --profile-steps 20 \
    --output "$RUN_ROOT/$mode" \
    2>&1 | tee "$RUN_ROOT/$mode.log"
done
```

每种模式加载一次模型，完成所选 6 条请求的预热，再额外分析第一条请求，最后
执行正常测量。额外诊断的输出及计数单独保存，不计入正式 pass 的统计。
分析器写文件可能需要一段时间，应等待进程结束。

额外诊断报告是各模式输出目录中的 `<mode>-profile.json`。
PyTorch 追踪文件位于 `traces/<mode>/` 下。保留 `*.pt.trace.json.gz`
时间线及 `*.profiler_out.txt` 算子摘要；可以用 Perfetto 查看时间线。
第一次分析已关闭堆栈、形状和内存记录，减少分析器自身的开销。

## 3. 用 Nsight Systems 看 CPU/GPU 等待

如果 `nsys --version` 能正常输出版本，使用下面的命令。若未安装，可先完成
上面的 PyTorch 路线；安装方式见 NVIDIA 官方说明，避免随意修改现有 CUDA 环境。

```bash
nsys --version
RUN_ROOT="$(mktemp -d "$ASSETS/runs/profile_nsys_XXXXXXXX")"
mkdir "$RUN_ROOT/reports"
printf '结果目录：%s\n' "$RUN_ROOT"

for mode in dspark chain7 adapt0.05; do
  nsys profile \
    --trace=cuda,nvtx,osrt \
    --sample=none --cpuctxsw=none \
    --trace-fork-before-exec=true \
    --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi \
    --capture-range-end=repeat \
    --output="$RUN_ROOT/reports/$mode" \
    "$PY" -P -u benchmarks/benchmark_treespark.py \
      --target "$ASSETS/checkpoints/Qwen3-4B" \
      --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
      --data-dir "$ASSETS/eval_datasets" \
      --modes "$mode" \
      --skip 8 --per-dataset 1 --max-new-tokens 150 \
      --batch-size 1 --warmup 1 --repeats 1 \
      --profile cuda --profile-requests 1 \
      --profile-delay 2 --profile-steps 20 \
      --output "$RUN_ROOT/$mode" \
    2>&1 | tee "$RUN_ROOT/$mode.log"
done

for report in "$RUN_ROOT"/reports/*.nsys-rep; do
  nsys stats \
    --report nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
    "$report" > "${report%.nsys-rep}.stats.txt"
done
```

`--profile cuda` 会通过 vLLM 在实际 GPU worker 中启动和停止采集，外层 `nsys`
负责跟踪进程及 CUDA/NVTX 活动。两边必须配套；只添加 `--capture-range`
而不触发 worker 的启动接口，可能得到空报告。

`--capture-range-end=repeat` 允许采集结束后程序继续完成测量；报告名可能带
采集序号后缀，因此收集所有 `*.nsys-rep`。在本地 Nsight Systems 界面中打开
报告，可以同时查看 CPU 标记、CUDA API、GPU 内核和内存复制时间线。
这里关闭 CPU 采样和线程切换跟踪，仍然保留 CUDA 调用与阶段标记；如需 CPU
调用栈，应在下一次专项采集中再开启相关功能。

## 4. 确认抓到了正确区间

| 参数 | 含义 |
| --- | --- |
| `--profile-requests 1` | 额外诊断最前面的 1 条已选请求；三个模式使用相同请求 |
| `--profile-delay 2` | 启动会话后先跳过 2 次 worker 迭代 |
| `--profile-steps 20` | 最多采集之后的 20 次 worker 迭代 |

迭代数不是请求数，也不是输出 token 数。一个推测解码迭代可能产生多个 token。
跳过 2 次迭代不保证已经结束长提示词的分块预填充；应在时间线上确认采集窗口
主要是 generation/decode。短回答可能在达到上限前结束，因此以实际抓到的轮次为准。
如果窗口为空或太短，先用新输出目录把 `--profile-delay` 改成 `0` 检查。
PyTorch 模式未找到对应请求的时间线文件时会报错，避免把未采集到数据当成成功。
如果仍有首次编译，增加预热并单独记录首次成本。

时间线中可直接搜索以下标记：

| 精确标记 | 对应工作与观察重点 |
| --- | --- |
| `target.prepare_inputs`、`treespark.prepare_batch` | 后者嵌套在前者内；观察树输入、位置和路径元数据准备 |
| `attention.metadata`、`attention.block_mask.direct`、`attention.block_mask.generic` | 观察掩码构建；direct/generic 是不同构建路径 |
| `target.forward` | 目标模型计算；也可能包含掩码重建，关注多分支增加候选后的成本 |
| `target.sample`、`treespark.verify_batch`、`treespark.verify_path` | 前者包含采样处理和验证；树的后两项逐层嵌套，观察结果读回与等待 |
| `draft.generate`、`draft.backbone`、`dspark.select_chain` | 原生 DSpark 在 generate 内选链；TreeSpark 默认在 greedy generate 内用新 logits 逐层建树，CPU 堆回退时 generate 只保留基础 logits |
| `treespark.publish`、`treespark.expand` | 默认 greedy 的 publish 整批读回一次并组装树；只有 `--no-gpu-tree-expand` 或 `probabilistic` 回退时才会在 publish 内看到逐父节点的 `treespark.expand` |
| `treespark.commit` | hidden states / KV 整理；观察 `chain7` 是否仍有大量索引读写 |

比较起草总代价时，要看草稿生成到 `treespark.publish` 结束的整个区间，而不能只比
publish。FULL 回放不会重新执行图内的 Python 标记，应在真实请求中定位草稿的
`cudaGraphLaunch` 及其 GPU 工作，不要把缺少 `draft.generate` 标记解释为没有建树。
父范围已包含子范围，例如 `treespark.verify_batch` 包含 `treespark.verify_path`，不能重复相加。
`--profile` 自动给子进程启用 `TREESPARK_PROFILE_RANGES=1` 阶段标注；默认不启用，
正常性能复测无需手动设置这个环境变量。未传入 `--profile` 时，脚本将标注设置为
关闭，并移除继承的 `TREESPARK_PROFILE_KIND`，避免上次诊断留下的环境变量影响测速。

先比较 `dspark` 和 `chain7` 的同类生成轮次，再看 `adapt0.05` 是否用更多计算
换到了足够多的输出。将每轮耗时、每个输出 token 的耗时以及接受数量一起看。
CPU 阶段范围包含发起 GPU 工作和等待，不能和对应的 GPU 时间直接相加。
`.tolist()` 或同步调用耗时长，也可能是等待前面的计算完成；要看前后的依赖。
不要为了计时在每个阶段插入 `torch.cuda.synchronize()`，这会改变原有执行方式。

## 5. 保存这些文件，再验证具体改动

保留整个 `RUN_ROOT`，至少包括：

- 每个模式的 `manifest.json`、`<mode>.json`、`<mode>-profile.json` 和输出 token 文件；
- PyTorch 的时间线及摘要，或 Nsight 的 `*.nsys-rep` 与 `*.stats.txt`；
- 三份运行日志，尤其是编译、回退或采集警告。

先根据时间线选定一项改动，例如跳过来源和目标相同的 KV 复制，再检查输出，
最后在**不带分析器、不带 `--profile`** 的情况下重跑原来的 102 条正式测试。
即使诊断脚本后来执行了正常测量，整个进程仍受分析器和额外预热影响，这些速率
只用于诊断参考，不应替代原有正式性能数字。

```bash
FINAL_ROOT="$(mktemp -d "$ASSETS/runs/treespark_recheck_XXXXXXXX")"
"$PY" -P -u benchmarks/benchmark_treespark.py \
  --target "$ASSETS/checkpoints/Qwen3-4B" \
  --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
  --data-dir "$ASSETS/eval_datasets" \
  --modes dspark chain7 adapt0.05 \
  --skip 8 --per-dataset 17 --max-new-tokens 150 \
  --batch-size 1 --warmup 1 --repeats 3 \
  --output "$FINAL_ROOT/results" \
  2>&1 | tee "$FINAL_ROOT/run.log"
```

需要分析原生默认配置的差距时，再用相同方法单独采集 `native_dspark`；不要在
第一轮同时改变注意力后端、编译和调度设置，否则难以判断是哪一项产生影响。

进一步参考仓库的 [Profiling vLLM](../../contributing/profiling.md) 和
[NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。

## 6. 只改变 enforce_eager，定位默认 DSpark 的速度优势

`native_dspark_eager` 是显式选择才运行的对照模式；不改变默认模式列表。
它与 `native_dspark` 的引擎传参只相差 `enforce_eager=True`。两者都使用相同
DSpark 方法、草稿模型、7 个候选、提示词、随机种子和停止规则。

| 模式 | 注意力与调度 | 模型级编译和 CUDA Graph |
| --- | --- | --- |
| `native_dspark` | vLLM 默认选择 | vLLM 默认选择 |
| `native_dspark_eager` | 同样交给 vLLM 默认选择 | 设置 `enforce_eager=True` |
| `dspark` | 强制 FlexAttention、同步调度 | 设置 `enforce_eager=True` |

这轮测试测量 `enforce_eager` 这一开关的整体影响，它同时改变模型级编译和
CUDA Graph 设置，不能单独归因于其中一个。`native_dspark_eager` 不启用树算法。

将本地改动通过 Git 同步到服务器后，在服务器 Bash 中执行：

```bash
conda activate /NVME2/liangyy/envs/treespark_vllm
cd /NVME2/liangyy/vllm
set +e
set +u
set -o pipefail

PY=/NVME2/liangyy/envs/treespark_vllm/bin/python
ASSETS=/NVME2/liangyy/TreeSpark
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

"$PY" -P benchmarks/benchmark_treespark.py --help
"$PY" -P -c 'import vllm; print(vllm.__file__)'

mkdir -p "$ASSETS/runs"
RUN_ROOT="$(mktemp -d "$ASSETS/runs/dspark_eager_XXXXXXXX")"
printf '结果目录：%s\n' "$RUN_ROOT"

"$PY" -P -u benchmarks/benchmark_treespark.py \
  --target "$ASSETS/checkpoints/Qwen3-4B" \
  --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
  --data-dir "$ASSETS/eval_datasets" \
  --modes native_dspark native_dspark_eager dspark \
  --skip 8 --per-dataset 17 --max-new-tokens 150 \
  --batch-size 1 --warmup 1 --repeats 3 \
  --output "$RUN_ROOT/results" \
  2>&1 | tee "$RUN_ROOT/run.log"

cat "$RUN_ROOT/results/summary.md"
```

帮助中应出现 `native_dspark_eager`，`vllm.__file__` 应指向当前服务器仓库。
本轮不要添加 `--profile`，也不要用 `nsys` 包裹命令。保持所选 GPU 空闲，三个
模式按顺序运行；每个模式使用102条请求预热一次，再测量3遍。不需要重新安装
Python 依赖或编译 CUDA 扩展。

每个模式的 JSON 保存以下信息：

- `engine_options`：传给 LLM 的输入参数；两种 native 模式只相差 eager 开关。
- `frontend_config`：前端解析后的 eager、编译、CUDA Graph、调度设置。
- `profiling`：本次是否启用分析和阶段标记。
- `passes`：各次测速、输出数量与草稿接受统计。

前端的 `attention_backend_request="auto"` 不代表已确认实际注意力后端；GPU
worker 也可能调整 CUDA Graph 模式。保留完整 `run.log`，检查两个 native 模式
实际选中的注意力后端、调度设置以及回退日志。若它们发生其他变化，本轮测到
的是 eager 开关及其连带配置变化，需要固定额外变化后再做严格隔离。

先比较同一次运行的 `native_dspark` 与 `native_dspark_eager`，再看后者距离
`dspark` 多远。前者体现 eager 开关的整体影响，后者还包含注意力和调度差异。
不能把不同因素的贡献直接相加，也不要拿旧的317 tokens/s直接代替这轮基线。
若差异接近重复测量波动，再换顺序用新目录复测。

分析时提供整个 `RUN_ROOT`，至少包括 `results/summary.md`、`results/summary.json`、
三个模式的结果 JSON 和 `run.log`。

## 7. 编译与 CUDA Graph 接入后的服务器验收

下面是待在服务器执行的验收流程，不代表已经通过 GPU 验证。先验证输出，再
确认真实请求使用了图回放，最后测量吞吐。适用范围是当前 Qwen3、单张 NVIDIA
GPU、FlexAttention 配置。默认使用同步调度，另设异步调度验收组；通过这些
检查不等于已经完成
[全部 DSpark 功能适配](treespark_parity.md)。

`--execution` 的默认值仍为 `eager`。验证脚本和 benchmark 使用以下四组设置：

| 参数值 | 模型级编译 | 请求的 CUDA Graph 模式 |
| --- | --- | --- |
| `eager` | `enforce_eager=True` | 关闭 |
| `compile` | `VLLM_COMPILE` | `NONE`，单独检查模型编译 |
| `piecewise` | `VLLM_COMPILE` | `PIECEWISE` |
| `full` | `VLLM_COMPILE` | `FULL_AND_PIECEWISE`，解码优先完整图，预填充分段图 |

表格描述的是传入设置。实际目标模型和草稿模型采用什么模式，还要检查 worker
状态和生成时间线；`full` 可以将 greedy 建树纳入草稿图，但发布、验证和 KV 整理不在这张图内。

benchmark 的每批 token 预算现在不超过 `batch_size × max_model_len`，
并对所有模式和执行方式使用同一规则。例如 batch size 为 1、序列上限为 384
时，预算是 384，不再固定为 2048。旧配置在编译预热时会把 2048 个 token
放入只有 384 个 token 容量的模拟请求，导致 FlexAttention 的 24 列页表与
128 列掩码不匹配。这是本实验的配置修正，未修复 vLLM 内部对所有超容量
预热输入的处理。同步修复后应在新目录重跑 eager、compile、full，不能把旧预算
的 eager 结果直接用于严格消融。实际参数保存在各模式 JSON 的 `engine_options`。

direct 和 generic block-mask builder 的完整图路径都已实现，**待服务器验证**。
generic 路径现在会把“部分可见块”和“整块可见块”的索引、计数一起更新到固定
缓冲区，再由已捕获的图读取；构造这些列表仍在图外完成，还需要额外缓冲区显存。
新增的草稿采样策略和草稿 top-k 投影也处于“已实现、待服务器验证”状态。
单设备异步调度也已实现，**待服务器验证**。调度器预留 M 个节点位置，worker
只验证实际生成的 K 个节点；多出的 M−K 个位置必须回滚，不能计入提议节点数。
空树仍生成一个普通目标 token。结构化输出请求仍走普通目标解码，
与树请求混合运行也不代表语法约束已经支持树验证。思考预算和返回采样候选集合
已有树路径实现，**待服务器验证**：前者只读取本分支祖先，后者只返回最终接受
路径的候选集合。默认 greedy 只在发布时整批读回，CPU 堆回退仍有逐父节点同步；
验证中的同步也仍然存在。开启异步调度本身不能证明吞吐提升。

### 7.1. 准备环境并运行小检查

在 Git 同步完成后，进入服务器仓库执行：

```bash
conda activate /NVME2/liangyy/envs/treespark_vllm
cd /NVME2/liangyy/vllm
set +e
set +u
set -o pipefail

PY=/NVME2/liangyy/envs/treespark_vllm/bin/python
ASSETS=/NVME2/liangyy/TreeSpark
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1
mkdir -p "$ASSETS/runs"

"$PY" -P -c 'import vllm, torch; print(vllm.__file__); print(torch.__version__); print(torch.cuda.get_device_name())'
"$PY" -P examples/features/speculative_decoding/treespark_validate.py --help
"$PY" -P benchmarks/benchmark_treespark.py --help

VERIFY_ROOT="$(mktemp -d "$ASSETS/runs/treespark_graph_verify_XXXXXXXX")"
printf '验证目录：%s\n' "$VERIFY_ROOT"
git rev-parse HEAD > "$VERIFY_ROOT/commit.txt"
git status --short > "$VERIFY_ROOT/git-status.txt"

"$PY" -P -m pytest tests/v1/spec_decode/test_treespark.py -v \
  2>&1 | tee "$VERIFY_ROOT/unit-tests.log"

"$PY" -P -m pytest tests/v1/core/test_async_scheduler.py -v \
  2>&1 | tee "$VERIFY_ROOT/async-scheduler-tests.log"

"$PY" -P -m pytest tests/v1/test_outputs.py -k sampling_mask -v \
  2>&1 | tee "$VERIFY_ROOT/sampling-mask-tests.log"

"$PY" -P -m pytest tests/v1/worker/test_gpu_thinking_budget.py -v \
  2>&1 | tee "$VERIFY_ROOT/thinking-budget-tests.log"

"$PY" -P -m pytest -v \
  tests/kernels/test_flex_attention.py::test_flex_full_graph_replay_refreshes_context_and_tree_mask \
  tests/kernels/test_flex_attention.py::test_flex_generic_full_graph_refreshes_partial_and_full_block_lists \
  tests/kernels/test_flex_attention.py::test_flex_attention_request_count_changes_reuse_compiled_graph \
  2>&1 | tee "$VERIFY_ROOT/flex-graph-tests.log"

"$PY" -P -u examples/features/speculative_decoding/treespark_validate.py \
  --target "$ASSETS/checkpoints/Qwen3-4B" \
  --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
  --execution eager --max-tokens 8 \
  --max-nodes 7 --max-children 1 --theta 0 \
  --output-dir "$VERIFY_ROOT/smoke-eager" \
  2>&1 | tee "$VERIFY_ROOT/smoke-eager.log"
```

`vllm.__file__` 必须指向刚同步的仓库，两份帮助都应包含 `--execution`、
`--async-scheduling` 和 `--generic-attention`。调度器检查同时覆盖共享的原生
异步行为、预留位置回滚和真实节点计数，但不能代替完整模型的异步运行验证。
单元测试包含真实 CUDA Graph 回放的小张量检查，但不加载完整模型；后面的
FlexAttention 回归共有以下 9 个参数用例，都应为 `PASSED`：

- direct/generic × 树注意力/普通因果/非因果，共 6 项；检查上下文跨页增长、
  同宽不同树，以及保留树结构时真实行数从 4 减到 3、2 的补齐行回放。
- generic 的部分块与完整块相互切换、物理页重新映射，共 1 项。
- direct/generic 在同一捕获尺寸内改变请求数，共 2 项。

因环境条件而 `SKIPPED` 不算覆盖。验证脚本才检查完整模型输出。任何一步失败
都先保留日志并处理，不把后续测速成功当作正确性检查的替代。

### 7.2. 四种执行方式分别与 eager 对照

在同一个 Bash 会话中定义函数，随后运行默认的多分支树用例。每次验证都会用
独立进程分别运行 `target`、`dspark`、`treespark`，每个模式包含 4 条固定提示词
和两组采样参数：greedy，以及 `temperature=0.8, top_k=1`。

```bash
run_validation_case() {
  local case_name="$1"
  shift
  mkdir "$VERIFY_ROOT/$case_name"
  local execution
  for execution in eager compile piecewise full; do
    local -a reference=()
    if [ "$execution" != eager ]; then
      reference=(--reference-dir "$VERIFY_ROOT/$case_name/eager")
    fi
    "$PY" -P -u examples/features/speculative_decoding/treespark_validate.py \
      --target "$ASSETS/checkpoints/Qwen3-4B" \
      --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
      --execution "$execution" \
      "${reference[@]}" "$@" \
      --output-dir "$VERIFY_ROOT/$case_name/$execution" \
      2>&1 | tee "$VERIFY_ROOT/$case_name/$execution.log"
  done
}

run_validation_case default

run_validation_case generic --generic-attention

run_validation_case async --async-scheduling

run_validation_case async-generic --async-scheduling --generic-attention

run_validation_case async-empty --async-scheduling --theta 1

run_validation_case async-topk1 --async-scheduling --draft-topk 1
```

默认用例是 64 个输出 token、最多 16 个树节点、每个节点最多 3 个孩子，
`theta=0`，忽略 EOS。它会检查两层对照：当前执行方式下 DSpark/TreeSpark 与
目标模型一致，以及优化后的每个模式与**同模式的 eager 输出**一致。例如
`full/treespark.json` 对照 `eager/treespark.json`，而不是只看 full 下三个模式
是否同时产生了相同结果。

`generic` 这一组显式设置 `block_size=16` 和
`attention_config.flex_attn_kv_block_size=32`，目标和草稿都选择 FlexAttention。
它也会先运行自己的 eager 基线，随后检查 compile、piecewise、full。必须确认
worker 的实际目标和草稿后端均为 `FLEX_ATTENTION`。还要检查记录的
`attention_builders`：目标项的 `draft=false`，草稿项的 `draft=true`；两类项
都应为 `direct_build=false`、`cache_block_size=16`、`kv_block_size=32`。
仅设置目标后端而让草稿自动选择，或者仅看见 FlexAttention 名称，都不能证明
generic 草稿路径已经覆盖。直接构造 `LLM` 时，对应的关键配置为：

```python
from vllm import LLM

llm = LLM(
    model="/NVME2/liangyy/TreeSpark/checkpoints/Qwen3-4B",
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
        "model": "/NVME2/liangyy/TreeSpark/checkpoints/dspark_qwen3_4b_block7",
        "num_speculative_tokens": 7,
        "attention_backend": "FLEX_ATTENTION",
        "treespark": {"max_nodes": 16, "max_children": 3, "theta": 0.0},
    },
)
```

这段配置用于说明如何选中路径；只启动成功并不代表验收通过。输出、logprob、
实际树活动和真实请求的图回放仍按本节流程检查。同步的 direct/generic 验收
不能代替异步调度验收。

`async` 和 `async-generic` 分别检查默认和 generic 注意力下的异步路径。
每组都先生成自己的异步 eager 结果，再与同组的 compile、piecewise、full
比较；不能拿同步 eager 目录替代。检查 `worker_execution.async_scheduling`
确实为 `true`，验证脚本也会拒绝实际设置与请求设置不一致的运行。

`async-empty` 使用 `theta=1` 强制空树，检查预留了节点位置却没有实际节点时，
输出仍与目标模型一致、位置正确回滚。TreeSpark 指标中的 `draft_rounds` 应大于
0，`verified_nodes` 和 `accepted_tokens` 应为 0。`async-topk1` 使用草稿
`top-k=1`，实际提议只沿单个分支展开，检查最多预留 16 个位置而只使用至多
7 个节点时的处理；TreeSpark 指标应满足
`0 < verified_nodes <= 7 * draft_rounds`。这两组不要求平均树宽超过 7，
也不能替代 `async` 默认宽树组的覆盖证据。默认 64-token 验证会将这两种预期
树形写入 `coverage.expected_tree_shape` 并检查对应节点计数；仍应保留指标与
输出比较的完整记录。

查看各目录的 `comparison.json` 和日志中的 `PASS`/`FAIL`：

- `passed` 必须为 `true`，输入 token、输出 token 和终止原因要一致；已输出
  token 的原始 logprob 使用原有绝对误差上限 `0.1`，不要为通过测试而放宽。
- `comparisons` 中优化模式应有 `reference="eager_same_mode"` 的记录。
- 默认用例的 `coverage` 还要求实际进行推测、接受候选，并且 TreeSpark 平均
  每轮验证节点数超过 7。只退回普通解码而得到相同文本，不能算树功能通过。
- `worker_execution` 记录模型编译模式、目标/草稿图模式、捕获图数量和注意力
  后端；其中 `attention_builders` 用于核对实际 direct/generic 路径和块大小。
  `async_scheduling` 用于核对实际调度方式。它证明 worker 的状态，不能单独
  证明实际生成使用了图回放或调度工作确实发生重叠。

`top_k=1` 只保留一个可能输出的 token。这一用例会经过随机验证代码，但仍不能
证明一般随机采样的分布正确，也不替代模型准确率评估。出现差异时，保存第一处
不一致的 prompt、token 和对应配置，再判断是实现错误还是需要专项数值分析。

### 7.3. 检查输出上限和 EOS

默认用例通过后，继续在同一会话执行。每个边界用例都会先生成自己的 eager
基线，避免将不同输出上限或 EOS 设置的结果混在一起比较：

```bash
for max_tokens in 1 7 8; do
  run_validation_case "cap-$max_tokens" --max-tokens "$max_tokens"
done

run_validation_case eos --max-tokens 256 --respect-eos

run_validation_case chain7 --max-tokens 64 \
  --max-nodes 7 --max-children 1 --theta 0

run_validation_case adaptive --max-tokens 64 \
  --max-nodes 64 --max-children 8 --theta 0.05

run_validation_case draft-probabilistic --draft-sample-method probabilistic

run_validation_case draft-topk-greedy \
  --draft-sample-method greedy --draft-topk 32

run_validation_case draft-topk-probabilistic \
  --draft-sample-method probabilistic --draft-topk 32
```

1 token 检查几乎来不及推测就结束的请求；7 和 8 token 检查输出上限附近的
候选截断。较短或提前结束的请求可能没有完整推测轮次，所以这些自定义用例
只报告推测覆盖率，不强制满足默认用例的宽树要求。它们通过后，仍要保留
7.2 中确实执行过多分支验证的证据。

EOS 用例要同时查看输出记录的 `finish_reason` 和 `stop_reason`。如果所有请求
都仍以 `length` 结束，只能说明启用 EOS 的配置能够运行，不能宣称已经覆盖
“提前遇到 EOS”这一行为；需要补充会实际生成 EOS 的请求。自适应用例用来
改变树宽和分支，其参数也不替代后面的正式数据集测试。

后三组检查新增的草稿策略与 top-k 投影。`--draft-topk 32` 约束草稿的 Markov
投影候选集合，与验证用例中目标采样的 `top_k=1` 是两个不同设置。它们仍属于
确定目标分布的回归测试，不能替代一般随机分布检验或模型准确率评估。

### 7.4. 用短时间线确认真实回放

正确性通过后，再诊断 `full`。下面使用 Nsight Systems，参数含义与第 3、4 节
相同；没有 `nsys` 时，可使用第 2 节的 PyTorch 路线并添加 `--execution full`。
以下命令默认检查 direct 路径。要检查 generic，使用新的 `TRACE_ROOT`，并在
benchmark 命令中加 `--generic-attention`；两组时间线和日志分别保存。

```bash
TRACE_ROOT="$(mktemp -d "$ASSETS/runs/treespark_graph_trace_XXXXXXXX")"
mkdir "$TRACE_ROOT/reports"

for mode in dspark chain7 adapt0.05; do
  nsys profile \
    --trace=cuda,nvtx,osrt \
    --sample=none --cpuctxsw=none \
    --trace-fork-before-exec=true \
    --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi \
    --capture-range-end=repeat \
    --output="$TRACE_ROOT/reports/$mode" \
    "$PY" -P -u benchmarks/benchmark_treespark.py \
      --target "$ASSETS/checkpoints/Qwen3-4B" \
      --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
      --data-dir "$ASSETS/eval_datasets" \
      --modes "$mode" --execution full \
      --skip 8 --per-dataset 1 --max-new-tokens 150 \
      --batch-size 1 --warmup 1 --repeats 1 \
      --profile cuda --profile-requests 1 \
      --profile-delay 2 --profile-steps 20 \
      --output "$TRACE_ROOT/$mode" \
    2>&1 | tee "$TRACE_ROOT/$mode.log"
done

for report in "$TRACE_ROOT"/reports/*.nsys-rep; do
  nsys stats \
    --report nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
    "$report" > "${report%.nsys-rep}.stats.txt"
done
```

在真实生成区间查找 `cudaGraphLaunch`，结合 `target.forward`、`draft.generate`
和 GPU 工作的对应关系，分别判断目标模型与草稿模型是否回放。只看到启动时
捕获图，或者显存估算时的临时捕获，不算通过。图回放不会重新执行图内部的
Python，因此某个内部阶段标记没有再次出现，也不能单凭这一点判定漏执行。

检查每个模式 JSON 的 `worker_state_after_load` 和
`passes[*].worker_execution_state`：实际注意力后端、编译模块、目标/草稿图
模式、捕获尺寸和编译计数都应与日志和时间线互相印证。generic 用例还应按
7.2 的要求核对 `attention_builders` 中目标和草稿的构建路径及块大小。
这些状态通过 `collective_rpc("get_model_runner_execution_state")` 读取，
只传递方法名和普通数据，不需要开启 `VLLM_ALLOW_INSECURE_SERIALIZATION`。
如果旧测速脚本在模型加载后出现 `Object of type <class 'function'> is not serializable`，
说明状态读取失败，尚未进入该模式的测速；同步修复后的脚本和 worker 代码后，
使用全新的结果目录重跑。不能将空的汇总表当作编译或图执行的测量结果。
不同形状的预填充或
不适合完整图的批次可能走分段图或回退；要确认正常解码确实用图，并记录回退
发生在哪些输入上。若出现捕获错误、反复重新编译或始终回退，先定位原因，
不要删除报错或改回 eager 后将这组结果当作 full 的性能。

### 7.5. 关闭分析器后正式测速

前面检查通过后，使用全新进程、全新目录，不带 `--profile`，也不用 `nsys`
包裹。四组只改变执行方式，保持 FlexAttention、同步调度、102 条请求、每条
最多 150 个新 token、batch size 1、一次预热和三次测量一致：

```bash
PERF_ROOT="$(mktemp -d "$ASSETS/runs/treespark_graph_perf_XXXXXXXX")"

for execution in eager compile piecewise full; do
  if "$PY" -P -u benchmarks/benchmark_treespark.py \
    --target "$ASSETS/checkpoints/Qwen3-4B" \
    --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
    --data-dir "$ASSETS/eval_datasets" \
    --modes dspark chain7 adapt0.02 adapt0.05 \
    --execution "$execution" \
    --skip 8 --per-dataset 17 --max-new-tokens 150 \
    --batch-size 1 --warmup 1 --repeats 3 \
    --output "$PERF_ROOT/$execution" \
    2>&1 | tee "$PERF_ROOT/$execution.log"; then
    printf '完成：%s\n' "$execution"
  else
    status=$?
    printf '失败：%s，退出码=%s；日志：%s\n' \
      "$execution" "$status" "$PERF_ROOT/$execution.log"
    break
  fi
done

"$PY" -P -u benchmarks/benchmark_treespark.py \
  --target "$ASSETS/checkpoints/Qwen3-4B" \
  --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" \
  --data-dir "$ASSETS/eval_datasets" \
  --modes native_dspark native_dspark_eager \
  --skip 8 --per-dataset 17 --max-new-tokens 150 \
  --batch-size 1 --warmup 1 --repeats 3 \
  --output "$PERF_ROOT/native" \
  2>&1 | tee "$PERF_ROOT/native.log"
```

`--execution` 只控制 `ar/dspark/chain7/adapt*`；`native_*` 保持各自原有配置，
所以 native 基线单独跑一组。不要将这次 `full` 与上次旧提交的 eager 数字当作
严格消融；以上四组的代码、模型和测试数据必须相同。

generic 的正式测量也要使用新的 `PERF_ROOT`，并给四个 `--execution` 运行都加
`--generic-attention`，保持同一路径的 eager 对照。单独记录 generic 构建掩码
的图外开销和缓冲区显存，不把通过图回放检查直接写成吞吐提升。

异步调度的时间线和正式测量也使用独立目录，并在对应命令中加
`--async-scheduling`；generic 异步组同时保留 `--generic-attention`。
四种执行方式都使用同一调度设置，再单独比较相同执行方式的同步与异步结果。
仍需保留构树、验证期间的 CPU/GPU 等待时间，不能因为配置为异步就忽略这些
开销；本节默认的同步测量结果不能直接充当异步性能结论。

分析时先比较同一模式从 eager 到 compile、piecewise、full 的变化，再比较
同一执行方式下 DSpark 与 TreeSpark 的差距。保留每个 pass 的实际输出数、
耗时、接受数和节点数；节点增多而接受数没有相应增加时，图加速也可能无法
抵消额外计算。首次编译/捕获耗时及显存占用应单独记录，不能混入预热后的
tokens/s，也不能因为稳态更快而省略启动成本。

将 `VERIFY_ROOT`、`TRACE_ROOT` 和 `PERF_ROOT` 三个目录完整保存。正确性结果、
真实回放证据、关闭分析器后的吞吐分别回答不同问题，缺少其中一项都不能
得出“TreeSpark 已完整接入编译和 CUDA Graph，并获得了多少加速”的结论。

### 7.6. 当前 Qwen3 的采样候选集合与思考预算

这两项也是“已实现、待服务器验证”。沿用 7.2 的 `run_validation_case` 函数、
环境变量和本地模型目录，先执行：

```bash
run_validation_case masks --sampling-mask
run_validation_case thinking-zero --thinking-budget 0
run_validation_case thinking-eight --thinking-budget 8
run_validation_case async-masks-thinking \
  --async-scheduling --sampling-mask --thinking-budget 8
```

每组仍比较 eager、compile、piecewise、full，保持自己的 eager 基线。
`--sampling-mask` 只运行 `temperature=0.8, top_k=1` 的确定性对照，改为返回
processed logprobs：每个 token 的候选集合应只包含自己，采样 logprob 应为 0。
被过滤词的 `-inf` 在 JSON 中保存为 `null`，不能误当成实际输出词的概率。
这组检查不能代替一般随机分布验证。

思考预算组使用 Qwen3 聊天模板，补齐输入末尾的 `<think>`，屏蔽自然生成的
起止标记，让预算机制负责强制输出 `</think>`。预算 0 时它应是第 1 个输出
token，预算 8 时应是第 9 个。检查每条输出的 `thinking_budget` 记录以及
`comparison.json`；非空树配置还必须有真实提议轮次和节点，不能仅靠退回普通
解码通过。保留默认 64-token 上限，不要把 `--max-tokens 1` 用作树活动验收。

7.1 中的 GPU 小测试分别覆盖非连续接受路径、无输出的预填充、紧凑候选列表和
位图回退，以及兄弟分支隔离、跨边界的多 token 标记、被拒分支不污染历史。
仓库还新增了两项真实 LLM 回归（eager/sync 和 full/async）；在测试模型缓存
已经就绪的环境运行：

```bash
"$PY" -P -m pytest -v \
  tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py \
  -k 'treespark_thinking_budget or treespark_sampling_masks' \
  2>&1 | tee "$VERIFY_ROOT/feature-llm-tests.log"
```

这些 pytest 用例通过模型仓库名称加载权重；前面的 validator 命令明确使用
你的本地 checkpoint。采样候选集合的 LLM 回归另用 `top_k=5, top_p=0.9`，
检查候选集合与处理后 logprobs 对齐，并对照开启/关闭记录时的 TreeSpark 输出。
这仍不能代替完整的随机分布和模型准确率评估。当前不扩展其他模型。

## 8. KV commit A/B

这里的 off/on 只比较**当前代码**的 KV 搬运是否回放独立的 CUDA Graph；两边的 target、draft 都用 `full`。两边都跳过原地行，且布局兼容时 eager 和 graph 都使用跨层 kernel。图只录“怎么搬”，每轮仍传入本轮的行号和槽位映射。若对比上一版代码，不要用这节重跑两组，见第 10 节。

### 先核对答案和时间线

将修改后的 vLLM（包括新增文件）同步到服务器上原来可运行的 checkout。下面使用已有的本地权重和数据。先确认所选卡空闲，否则更换 `CUDA_VISIBLE_DEVICES`。

```bash
cd /NVME2/liangyy/vllm
export PY=/NVME2/liangyy/envs/treespark_vllm/bin/python
export ASSETS=/NVME2/liangyy/TreeSpark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
"$PY" benchmarks/verify_treespark_kv_commit.py smoke --assets "$ASSETS"
```

脚本在 `$ASSETS/runs/commit-kv-smoke-*/` 新建 `off/` 和 `on/`，不改旧结果。两边各跑 `chain7` 和 `adapt0.05`，顺序处理请求、固定输入和贪心采样；核对每道题的输出 token ID、结束原因以及每次测量的草稿统计。它还核对**单独采集的那道题**，在 `adapt0.05` 的 off/on trace 中分别查找 `kv_eager` 和 `kv_graph`；`chain7` 只要求外层 `treespark.commit`。失败会返回非零而不是报告加速。默认采集和上次一样：GSM8K 第 9 条（index 8），跳过前 2 次 worker 迭代，最多截 20 次，**不是 20 道题**。想从 prefill 看到答完，在 `smoke` 命令加 `--full-request`（不跳过，最多 256 次迭代；本实验输出限 150 token）。

在 Perfetto 依次打开脚本打印的 `off/traces/<方法>/` 和 `on/traces/<同一方法>/` 下的 `.pt.trace.json[.gz]`。在同一道题中找 `treespark.commit.rows.N.move`：`N` 只统计真正换位置的行。全原地或未接受节点时只剩外层 `treespark.commit`。若短窗口没有 `move`，改看 `adapt0.05` 的长窗口。

- **先看走哪条路。** 展开 `treespark.commit`：off 的 KV 子段是 `treespark.commit.kv_eager`；on 走新路时是 `treespark.commit.kv_graph`，在对应 CPU 线程的 CUDA Runtime 轨道找同一时间内的 `cudaGraphLaunch`。只在 `target.forward` 里看到图不算。`on` 中出现 `kv_eager` 表示这一次回退；未接受节点或接受行全是原位时没有 KV 子段。
- **再看省在哪里。** 顶层 `treespark.commit` 的宽度是 CPU 到达/离开这段的墙钟时间；不是 GPU 等到做完的时间。在 GPU stream 上看属于这批工作的第一块开始到最后一块结束的跨度，以及下一次 `target.forward` 是否也提早。不同 profiler 可能把图显示成一块或很多子块；不要拿方块数量当加速，也不要把 CPU 和 GPU 时长相加。
- **真搬对了吗？** `tests/v1/spec_decode/test_treespark.py` 里有跨页搬、源和目标重叠、共享同一块缓存、同长度但地址表变化、连续回放和安全回退的用例；可在装好 pytest 的原环境另外跑：`PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$PY" -P -m pytest --noconftest -q tests/v1/spec_decode/test_treespark.py -k "commit_hidden or kv_commit"`。NVIDIA CUDA 环境中，适用的 GPU 用例应通过，不能把 skipped 当验证完成。

### 最后单独测速

```bash
"$PY" benchmarks/verify_treespark_kv_commit.py perf --assets "$ASSETS"
```

新目录 `commit-kv-perf-*/` 里不启用 profiler。每种方法用同样的 6×17 个完整请求，一次预热、三次正式测量。脚本核对两边的每个 token 和同一方法的验收统计，确认每次正式测量中 `adapt0.05` 的 KV 回放计数增长、`chain7` 的增量为 0，然后打印 off → on 的 tok/s 中位数、相对变化，以及同机同配置的 `dspark` 参考速度。它不要求 TreeSpark 与 DSpark 的输出逐项相等。`summary.json` 的 `tok_per_s_each` 能看到三次各自的波动；提升若和波动一样大，应在空闲 GPU 上复测，不要宣布胜负。单独使用原 `benchmark_treespark.py` 时，不带 `--commit-kv-cudagraph` 只关闭 KV 图回放，不关闭 identity 短路或 fused kernel。真有录图错误（如启动显存不足）会报错，不会静默重试；去掉开关可使用 eager commit。

## 9. Greedy 建树：CPU 堆与 GPU 草稿图 A/B

沿用 7.1 的服务器环境、`$PY` 和 `$ASSETS`。以下命令复用 `commit-vs-dspark-bdRK5VdU`
的 102 条输入、模型、FULL 执行、KV commit 图和预热次数；只切换 TreeSpark 的建树实现。
`dspark` 是同配置基准，`native_dspark` 保留原生默认设置，这两个模式都不受建树开关影响。

```bash
ROOT="$(mktemp -d "$ASSETS/runs/treespark_expand_XXXXXXXX")"
common=(--target "$ASSETS/checkpoints/Qwen3-4B"
        --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" --data-dir "$ASSETS/eval_datasets"
        --execution full --commit-kv-cudagraph --modes dspark native_dspark chain7 adapt0.05
        --draft-sample-method greedy --skip 8 --per-dataset 17 --max-new-tokens 150
        --batch-size 1 --warmup 1)
bench() { "$PY" -P -u benchmarks/benchmark_treespark.py "${common[@]}" "$@"; }

# 正式测速：两次独立启动，不开 profiler。
bench --no-gpu-tree-expand --repeats 3 --output "$ROOT/host"
bench --gpu-tree-expand --beam-width 8 --repeats 3 --output "$ROOT/gpu"

# 诊断另起进程。两边都采集首个已选请求，最多跟踪 256 次迭代。
trace=(--repeats 1 --profile torch --profile-requests 1 --profile-delay 0 --profile-steps 256)
bench --no-gpu-tree-expand "${trace[@]}" --output "$ROOT/host-trace"
bench --gpu-tree-expand --beam-width 8 "${trace[@]}" --output "$ROOT/gpu-trace"
```

先按题核对 `host/` 与 `gpu/` 下同一模式 `*-rep*-outputs.json` 的 `token_ids` 和
`finish_reason`，再比较 `summary.md` 中的 `accepted/round`、`nodes/round` 和 tokens/s。
`beam_width=8` 限制的是下一层继续展开的父节点数，不是每个父节点的孩子数；
`adapt0.05` 的候选路径可以变化，不能仅凭 publish 变短宣称加速。若要定位束宽影响，
可单独以 `--beam-width 64` 重跑该模式（此基准的节点预算为 64）。历史 accepted/round
（chain7 为 3.668、adapt0.05 为 4.602）及 adapt0.05 的 13.113 nodes/round 仅作参照，不是本次实测。

## 10. 用已有 GPU 建树基线验收 commit / verify / prepare 优化

已有 `treespark_gpu0_ovoofEil` 使用 GPU 建树和 KV 图；保留它，不运行老代码。以下命令仅在已同步新代码的服务器运行。先用 `nvidia-smi` 确认物理 0 号卡可用。

```bash
cd /NVME2/liangyy/vllm
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/NVME2/liangyy/envs/treespark_vllm/bin/python
ASSETS=/NVME2/liangyy/TreeSpark
"$PY" -P - <<'PY'
from pathlib import Path
import torch, vllm
from vllm.v1.worker.gpu.spec_decode.dspark.kv_commit import _copy_kv_rows_fused_kernel
assert Path(vllm.__file__).resolve().parent.parent == Path.cwd().resolve(), vllm.__file__
assert torch.cuda.device_count() == 1, "预期只对本实验暴露物理 GPU 0"
print(vllm.__file__, torch.cuda.get_device_name(0))
PY
"$PY" -P -m pytest tests/v1/spec_decode/test_treespark.py tests/v1/worker/test_gpu_thinking_budget.py -v
```

回归通过后，测新代码的两个模式；独立进程采 trace，不用诊断 run 计算加速：

```bash
mkdir -p "$ASSETS/runs"
ROOT=$(mktemp -d "$ASSETS/runs/treespark_hotpath_gpu0_XXXXXXXX")
printf '结果：%s\n' "$ROOT"
nvidia-smi -i 0 --query-gpu=index,uuid,pci.bus_id,name,memory.used,utilization.gpu --format=csv > "$ROOT/gpu-before.csv"
# 只同步了未提交的文件时，Git HEAD 可能与基线相同，另存实际代码的哈希。
sha256sum vllm/v1/worker/gpu/spec_decode/dspark/{kv_commit,cudagraph,tree,treespark}.py > "$ROOT/sources.sha256"
common=(--target "$ASSETS/checkpoints/Qwen3-4B"
        --draft "$ASSETS/checkpoints/dspark_qwen3_4b_block7" --data-dir "$ASSETS/eval_datasets"
        --modes chain7 adapt0.05 --execution full --commit-kv-cudagraph --gpu-tree-expand
        --beam-width 8 --draft-sample-method greedy --skip 8 --per-dataset 17
        --max-new-tokens 150 --batch-size 1 --warmup 1)
"$PY" -P -u benchmarks/benchmark_treespark.py "${common[@]}" --repeats 3 --output "$ROOT/perf"
"$PY" -P -u benchmarks/benchmark_treespark.py "${common[@]}" --repeats 1 --profile torch \
  --profile-requests 1 --profile-delay 0 --profile-steps 256 --output "$ROOT/profile"
find "$ROOT/profile/traces" -name '*.pt.trace.json.gz' -print
"$PY" -P benchmarks/verify_treespark_kv_commit.py compare \
  --baseline "$ASSETS/runs/treespark_gpu0_ovoofEil/perf" --candidate "$ROOT/perf" --profile "$ROOT/profile"
```

最后一条只读取已有 JSON，不需 GPU，也可以在两份结果都下载到本机后执行。它逐模式、逐次比较输入哈希、102 条请求的 token 序列、结束原因和草稿计数，然后打印新旧吞吐中位数。`--profile` 还核对诊断请求的输出。每个模式首个请求的同一份 trace 必须同时包含 stage、verify_path、commit 及 GPU 上的 `_stage_tree_attention_kernel`。`chain7` 不应进入 KV eager 或 graph；`adapt0.05` 则必须出现 `treespark.commit.kv_graph` 和实际的 `_copy_kv_rows_fused_kernel`、`_copy_2d_rows_fused_kernel`，避免把回退实现的 replay 误当成融合成功。只下载了正式结果时可省略 `--profile`。基线 `adapt0.05` 为 281.51 tok/s、4.602 accepted/round；速度目标不是验收结果。在 Perfetto 打开新旧 `profile/traces/<模式>/*.pt.trace.json.gz`，对照同一请求的 `treespark.prepare_batch`、`treespark.stage_attention`、`treespark.verify_batch/verify_path` 和 `treespark.commit`。新的 stage 在 prepare 之外，应连同它的 HtoD、kernel 及下一次 forward 一起看，不要只比较变短的 CPU 标记。
