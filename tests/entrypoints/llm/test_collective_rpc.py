# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch

from vllm import SamplingParams

from ...utils import create_new_process_for_each_test


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("backend", ["mp", "ray"])
@create_new_process_for_each_test()
def test_collective_rpc(tp_size, backend, monkeypatch, vllm_runner):
    if torch.accelerator.device_count() < tp_size:
        pytest.skip(f"Not enough GPUs for tensor parallelism {tp_size}")
    if tp_size == 1 and backend == "ray":
        pytest.skip("Skip duplicate test case")
    if tp_size == 1:
        backend = None

    # intentionally define the method and class in the test function,
    # to test if they can be serialized and sent to the workers
    def echo_rank(self):
        return self.rank

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        "hmellor/tiny-random-LlamaForCausalLM",
        enforce_eager=True,
        load_format="dummy",
        tensor_parallel_size=tp_size,
        distributed_executor_backend=backend,
    ) as runner:
        assert runner.llm.collective_rpc(echo_rank) == list(range(tp_size))


@create_new_process_for_each_test()
def test_execution_state_rpc_without_pickle(monkeypatch, vllm_runner):
    """Inspect the real worker before and after generation without serializing code."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with vllm_runner(
        "hmellor/tiny-random-LlamaForCausalLM",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        max_num_batched_tokens=128,
        gpu_memory_utilization=0.1,
    ) as runner:
        before = runner.llm.collective_rpc("get_model_runner_execution_state")
        outputs = runner.llm.generate(
            ["Hello"],
            SamplingParams(temperature=0, max_tokens=2, ignore_eos=True),
            use_tqdm=False,
        )
        after = runner.llm.collective_rpc("get_model_runner_execution_state")

        assert len(outputs) == 1
        assert outputs[0].finished
        assert len(outputs[0].outputs[0].token_ids) == 2
        assert outputs[0].outputs[0].finish_reason == "length"
        for snapshots in (before, after):
            assert len(snapshots) == 1
            assert json.loads(json.dumps(snapshots, allow_nan=False)) == snapshots
            state = snapshots[0]
            assert state["compilation_mode"] == "NONE"
            assert state["target_attention_backends"]
            assert state["target_compiled_submodule"] is False
            assert state["draft_attention_backends"] == []
            assert state["draft_compiled_submodule"] is None
            assert state["draft_sample_method"] is None
            assert state["draft_topk"] is None
            assert state["draft_graph"] is None
            assert state["target_graph"]["mode"] == "NONE"
            assert state["target_graph"]["captured_token_counts"] == []
            assert state["target_graph"]["captured_full_graphs"] == 0
