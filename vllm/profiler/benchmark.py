# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in stage annotations for the TreeSpark comparison benchmark.

The benchmark sets these variables before importing vLLM in each process.
Without them, decorators return the original functions. Ranges never add CUDA
synchronization; their CPU durations are not GPU execution times.
"""

import os
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from functools import wraps
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")
_KIND = (
    os.environ.get("TREESPARK_PROFILE_KIND")
    if os.environ.get("TREESPARK_PROFILE_RANGES") == "1"
    else None
)


def profile_range(name: str) -> AbstractContextManager:
    if _KIND == "torch":
        from torch.profiler import record_function

        return record_function(name)
    if _KIND == "cuda":
        from torch.cuda.nvtx import range as nvtx_range

        return nvtx_range(name)
    return nullcontext()


def commit_path_range(src: list[int], dst: list[int]) -> AbstractContextManager:
    if _KIND not in ("torch", "cuda"):
        return nullcontext()
    # These are the verifier's CPU lists. Never read a GPU tensor to tag a trace.
    path = "identity" if src == dst else "move"
    return profile_range(f"treespark.commit.rows.{len(src)}.{path}")


def profiled(name: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        if _KIND not in ("torch", "cuda"):
            return function

        @wraps(function)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            with profile_range(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate
