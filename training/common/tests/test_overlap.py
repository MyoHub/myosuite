# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""OverlappedUpdates: updates on a second thread and CUDA stream while the envs step."""

from __future__ import annotations

import pytest
import torch

from myosuite_training.overlap import OverlappedUpdates, use_overlap

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.tier1
def test_overlap_needs_cuda() -> None:
    with pytest.raises(ValueError, match="CUDA"):
        OverlappedUpdates(torch.device("cpu"), seed=0)


@pytest.mark.tier1
def test_use_overlap_on_cuda_only() -> None:
    cpu, gpu = torch.device("cpu"), torch.device("cuda")
    assert use_overlap(True, 16, gpu)
    assert not use_overlap(True, 16, cpu)
    assert not use_overlap(False, 16, gpu)
    with pytest.raises(ValueError, match="learning_starts >= 1"):
        use_overlap(True, 0, gpu)
    assert not use_overlap(True, 0, cpu)


@pytest.mark.tier1
@cuda
def test_updates_finish_before_the_main_stream_reads_them() -> None:
    device = torch.device("cuda")
    overlap = OverlappedUpdates(device, seed=3)
    weights = torch.zeros(4096, 4096, device=device)
    try:
        for step in range(1, 4):

            def run_updates(value: float = float(step)) -> None:
                # Long enough that an unsynchronized read would see the old value.
                for _ in range(5):
                    weights.copy_(weights @ torch.zeros_like(weights))
                weights.fill_(value)

            overlap.start(run_updates, alone=step == 1)
            busy = torch.ones(2048, 2048, device=device) @ torch.ones(
                2048, 2048, device=device
            )
            overlap.wait()
            assert busy[0, 0].item() == 2048.0
            assert bool((weights == step).all())
    finally:
        overlap.close()


@pytest.mark.tier1
@cuda
def test_the_update_generator_is_seeded() -> None:
    device = torch.device("cuda")
    draws = []
    for _ in range(2):
        overlap = OverlappedUpdates(device, seed=11)
        draws.append(torch.randn(8, device=device, generator=overlap.generator))
        overlap.close()
    torch.testing.assert_close(draws[0], draws[1])
