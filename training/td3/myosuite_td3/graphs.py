# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""CUDA graphs of the TD3 update step (``--cuda-graph``): the same kernels, launched once."""

from __future__ import annotations

from collections.abc import Callable

import torch

UpdateFn = Callable[
    [dict[str, torch.Tensor], bool],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
]


class UpdateGraphs:
    """Replays one update (a critic step, or a critic and actor step) as a CUDA graph.

    The first ``warmup`` calls of each variant run eagerly (they are real updates and
    initialise the optimizer state), then the variant is captured on the inputs of that
    call and replayed afterwards. Inputs are copied into static tensors, so the update
    function must read only the tensors of ``data`` and never branch on their values.

    Args:
        update: ``update(data, with_actor) -> (critic_loss, q_mean, actor_loss or None)``; runs the
            forward and backward passes, the optimizer steps and the target update.
        warmup: Eager updates of each variant before it is captured.
        n_variants: Variants the training uses (1 if every update steps the actor).
    """

    def __init__(self, update: UpdateFn, warmup: int = 2, n_variants: int = 2) -> None:
        self._n_variants = n_variants
        self._update = update
        self._warmup = warmup
        self._static: dict[str, torch.Tensor] | None = None
        self._seen = {False: 0, True: 0}
        self._graphs: dict[bool, torch.cuda.CUDAGraph] = {}
        self._outputs: dict[
            bool, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
        ] = {}

    @property
    def ready(self) -> bool:
        """Whether every variant is captured; no other CUDA work may run during a capture."""
        return len(self._graphs) == self._n_variants

    def step(
        self, data: dict[str, torch.Tensor], with_actor: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run one update on ``data``; returns the (static) loss tensors of its variant."""
        if self._static is None:
            self._static = {k: v.clone() for k, v in data.items()}
        else:
            for key, value in data.items():
                self._static[key].copy_(value)
        graph = self._graphs.get(with_actor)
        if graph is not None:
            graph.replay()
            return self._outputs[with_actor]
        if self._seen[with_actor] < self._warmup:
            self._seen[with_actor] += 1
            return self._update(self._static, with_actor)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.current_stream().synchronize()
        with torch.cuda.graph(graph):
            self._outputs[with_actor] = self._update(self._static, with_actor)
        self._graphs[with_actor] = graph
        graph.replay()
        return self._outputs[with_actor]
