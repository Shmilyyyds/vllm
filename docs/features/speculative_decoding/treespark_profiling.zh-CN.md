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
set -euo pipefail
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
| `draft.generate`、`draft.backbone`、`dspark.select_chain` | 原生 DSpark 的 generate 包含 backbone 和单链选择；TreeSpark 的 generate 包含 backbone 和基础输出头 |
| `treespark.publish`、`treespark.expand` | 构树与发布候选；观察 GPU 空档是否跟随候选读回、Python 决策 |
| `treespark.commit` | hidden states / KV 整理；观察 `chain7` 是否仍有大量索引读写 |

`draft.generate` 在两种实现中的边界不同：比较草稿总代价时，TreeSpark 还要看
它后面的 `treespark.publish`，不能只按同名范围直接比较。父范围已包含子范围，
例如 `treespark.verify_batch` 包含 `treespark.verify_path`，这些时间不能相加。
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

将本地这两个文件通过 Git 同步到服务器后，在服务器 Bash 中执行：

```bash
conda activate /NVME2/liangyy/envs/treespark_vllm
cd /NVME2/liangyy/vllm
set -euo pipefail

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
