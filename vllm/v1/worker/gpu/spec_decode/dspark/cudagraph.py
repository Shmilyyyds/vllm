# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dspark.treespark import TreeSparkBatch
    from vllm.v1.worker.utils import AttentionGroup


class TreeAttentionBuffers:
    """Tree inputs whose device addresses survive capture and graph replay."""

    def __init__(
        self,
        max_num_reqs: int,
        max_nodes: int,
        device: torch.device,
        max_num_tokens: int,
    ) -> None:
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.visibility = torch.zeros(
            (max_num_reqs, max_nodes + 1, max_nodes + 1),
            dtype=torch.bool,
            device=device,
        )
        self.anchor_offsets = torch.full(
            (max_num_reqs,), -1, dtype=torch.int64, device=device
        )

    def reset(self) -> None:
        self.visibility.zero_()
        self.anchor_offsets.fill_(-1)

    def stage(
        self,
        tree: "TreeSparkBatch | None",
        positions: torch.Tensor,
        num_actual_tokens: int | None = None,
    ) -> None:
        self.reset()
        num_tokens = positions.numel()
        if num_tokens > self.positions.numel():
            raise ValueError("TreeSpark positions exceed the captured buffer capacity")
        if num_actual_tokens is None:
            num_actual_tokens = num_tokens
        if not 0 <= num_actual_tokens <= num_tokens:
            raise ValueError("Invalid TreeSpark token count")
        if tree is not None and tree.positions.shape != positions.shape:
            raise ValueError("TreeSpark positions must match the padded input shape")
        self.positions[:num_tokens].zero_()
        source_positions = positions if tree is None else tree.positions
        self.positions[:num_actual_tokens].copy_(source_positions[:num_actual_tokens])
        if tree is None:
            return
        num_reqs, width, _ = tree.visibility.shape
        if num_reqs > self.visibility.shape[0] or width > self.visibility.shape[1]:
            raise ValueError("TreeSpark inputs exceed the captured buffer capacity")
        self.visibility[:num_reqs, :width, :width].copy_(tree.visibility)
        self.anchor_offsets[:num_reqs].copy_(tree.anchor_offsets)

    def prepare_capture(self, num_tokens: int) -> dict[str, torch.Tensor]:
        self.reset()
        return {"positions": self.positions[:num_tokens].zero_()}

    def bind(
        self,
        attn_groups: list[list["AttentionGroup"]],
        target_layer_names: set[str],
    ) -> None:
        from vllm.v1.attention.backends.flex_attention import (
            FlexAttentionMetadataBuilder,
        )

        for groups in attn_groups:
            for group in groups:
                if target_layer_names.isdisjoint(group.layer_names):
                    continue
                if not target_layer_names.issuperset(group.layer_names):
                    raise ValueError(
                        "TreeSpark target and draft metadata must be separate"
                    )
                for builder in group.metadata_builders:
                    if not isinstance(builder, FlexAttentionMetadataBuilder):
                        raise ValueError("TreeSpark requires FlexAttention metadata")
                    builder.tree_visibility = self.visibility
                    builder.tree_anchor_offsets = self.anchor_offsets
