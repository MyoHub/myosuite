# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Replay buffer and observation normalizer contracts."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from myosuite_training.buffer import (  # noqa: E402
    EmpiricalNormalization,
    SimpleReplayBuffer,
    bootstrap_discount,
)


def _push(
    rb: SimpleReplayBuffer, step: int, *, done: int = 0, timeout: int = 0
) -> None:
    """One single-env transition whose observation encodes ``step`` and reward is ``step + 1``."""
    rb.extend(
        {
            "observations": torch.full((1, 1), float(step)),
            "actions": torch.zeros(1, 1),
            "next": {
                "observations": torch.full((1, 1), float(step) + 0.5),
                "rewards": torch.tensor([float(step + 1)]),
                "dones": torch.tensor([done]),
                "truncations": torch.tensor([timeout]),
            },
        }
    )


def _by_start(batch: dict) -> dict[int, tuple[float, float, float, int, int]]:
    out = {}
    for i in range(batch["observations"].shape[0]):
        out[int(batch["observations"][i, 0])] = (
            float(batch["next"]["rewards"][i]),
            float(batch["next"]["effective_n_steps"][i]),
            float(batch["next"]["observations"][i, 0]),
            int(batch["next"]["dones"][i]),
            int(batch["next"]["truncations"][i]),
        )
    return out


@pytest.mark.tier1
def test_nstep_returns_stop_at_episode_ends() -> None:
    """3-step returns: hand-computed sums, cut at a termination and at a time-out."""
    gamma = 0.5
    rb = SimpleReplayBuffer(
        n_env=1, buffer_size=16, n_obs=1, n_act=1, n_steps=3, gamma=gamma
    )
    _push(rb, 0)
    _push(rb, 1, done=1)  # termination
    _push(rb, 2)
    _push(rb, 3, done=1, timeout=1)  # time-out
    _push(rb, 4)
    _push(rb, 5)
    _push(rb, 6)
    torch.manual_seed(0)
    seen = _by_start(rb.sample(batch_per_env=512))
    # Window from step 0 stops after the termination at step 1.
    assert seen[0] == (pytest.approx(1 + gamma * 2), 2.0, 1.5, 1, 0)
    # Window from step 2 stops at the time-out and keeps its true final observation.
    assert seen[2] == (pytest.approx(3 + gamma * 4), 2.0, 3.5, 1, 1)
    # A full window: r4 + g r5 + g^2 r6.
    assert seen[4] == (pytest.approx(5 + gamma * 6 + gamma**2 * 7), 3.0, 6.5, 0, 0)
    # Windows never start where they would run past the newest transition.
    assert max(seen) == 4


@pytest.mark.tier1
def test_bootstrap_discount_of_terminal_timeout_and_shortened_windows() -> None:
    rb = SimpleReplayBuffer(
        n_env=1, buffer_size=16, n_obs=1, n_act=1, n_steps=3, gamma=0.5
    )
    for step, (done, timeout) in enumerate(
        [(0, 0), (1, 0), (0, 0), (1, 1), (0, 0), (0, 0), (0, 0)]
    ):
        _push(rb, step, done=done, timeout=timeout)
    torch.manual_seed(0)
    batch = rb.sample(batch_per_env=512)
    bootstrap, discount = bootstrap_discount(batch["next"], 0.5)
    got = {
        int(obs): (float(b), float(d))
        for obs, b, d in zip(batch["observations"][:, 0], bootstrap, discount)
    }
    assert got[0] == (0.0, 0.25)  # terminal, window cut to 2 steps
    assert got[1] == (0.0, 0.5)  # terminal, 1 step
    assert got[2] == (1.0, 0.25)  # time-out bootstraps, window cut to 2 steps
    assert got[3] == (1.0, 0.5)  # time-out, 1 step
    assert got[4] == (1.0, 0.125)  # full 3-step window


@pytest.mark.tier1
def test_sampling_before_n_transitions_and_empty_buffer() -> None:
    rb = SimpleReplayBuffer(n_env=2, buffer_size=8, n_obs=1, n_act=1, n_steps=3)
    with pytest.raises(RuntimeError, match="empty"):
        rb.sample(batch_per_env=1)
    rb.extend(
        {
            "observations": torch.zeros(2, 1),
            "actions": torch.zeros(2, 1),
            "next": {
                "observations": torch.ones(2, 1),
                "rewards": torch.full((2,), 5.0),
                "dones": torch.zeros(2, dtype=torch.long),
                "truncations": torch.zeros(2, dtype=torch.long),
            },
        }
    )
    batch = rb.sample(batch_per_env=3)
    assert batch["observations"].shape == (6, 1)
    assert torch.equal(batch["next"]["effective_n_steps"], torch.ones(6))
    assert torch.equal(batch["next"]["rewards"], torch.full((6,), 5.0))


@pytest.mark.tier1
def test_wrapped_buffer_never_crosses_the_write_head() -> None:
    """After wrapping, no window may join the newest transition to the oldest one."""
    rb = SimpleReplayBuffer(
        n_env=1, buffer_size=4, n_obs=1, n_act=1, n_steps=3, gamma=1.0
    )
    for step in range(6):  # slots now hold steps 4, 5, 2, 3 (write head after 5)
        _push(rb, step)
    torch.manual_seed(0)
    seen = _by_start(rb.sample(batch_per_env=512))
    assert set(seen) == {2, 3, 4, 5}
    assert seen[5][1] == 1.0  # newest step: window truncated to itself
    assert seen[4][1] == 2.0
    assert seen[2] == (pytest.approx(3 + 4 + 5), 3.0, 4.5, 0, 0)
    # The temporary truncation mark at the write head is restored after sampling.
    assert int(rb.truncations[0, 1]) == 0


@pytest.mark.tier1
def test_normalizer_matches_batch_statistics() -> None:
    norm = EmpiricalNormalization(shape=2, eps=0.0)
    b1 = torch.tensor([[0.0, -1.0], [0.0, 1.0]])
    b2 = torch.tensor([[2.0, 3.0], [2.0, 5.0]])
    norm.update(b1)
    norm.update(b2)
    full = torch.cat([b1, b2])
    torch.testing.assert_close(norm.mean, full.mean(dim=0))
    torch.testing.assert_close(norm.std, full.std(dim=0, unbiased=False))
    norm.eval()
    before = norm.count.clone()
    norm(full)
    assert torch.equal(norm.count, before)  # eval mode never updates
