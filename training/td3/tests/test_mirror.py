# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tests of the mirror map, the mirror-equivariant actor and mirrored replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from myosuite_td3.mirror import MirrorMap, mirror_batch, mirror_names
from myosuite_td3.train import TD3Config, train_td3

ELBOW = "myoElbowPose1D6MRandom-v0"


def _map() -> MirrorMap:
    # obs: [left a, right a, midline m (sign -1), left b, right b]; act: [left, right, midline]
    return MirrorMap(
        obs_index=np.array([1, 0, 2, 4, 3]),
        obs_sign=np.array([1, 1, -1, 1, 1]),
        act_index=np.array([1, 0, 2]),
    )


@pytest.mark.tier1
def test_mirror_names_pairs_sides_and_keeps_midline() -> None:
    idx = mirror_names(["BIC_r", "BIC_l", "ERSP", "psoas_R", "psoas_L"])
    assert idx.tolist() == [1, 0, 2, 4, 3]
    with pytest.raises(ValueError, match="no left-right partner"):
        mirror_names(["BIC_r", "TRI_l"])


@pytest.mark.tier1
def test_map_rejects_non_involutions_and_inconsistent_signs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="involution"):
        MirrorMap(np.array([1, 2, 0]), np.ones(3), np.arange(2))
    with pytest.raises(ValueError, match="pair"):
        MirrorMap(np.array([1, 0]), np.array([1.0, -1.0]), np.arange(2))
    m = _map()
    m.save(tmp_path / "m.npz")
    loaded = MirrorMap.load(tmp_path / "m.npz")
    assert np.array_equal(loaded.obs_index, m.obs_index)
    assert np.array_equal(loaded.act_index, m.act_index)


@pytest.mark.tier1
def test_symmetric_actor_is_exactly_equivariant() -> None:
    from myosuite_td3.networks import SymmetricActor

    torch.manual_seed(0)
    oi, osg, ai = _map().tensors("cpu")
    actor = SymmetricActor(
        oi, osg, ai, n_obs=5, n_act=3, num_envs=4, hidden_dim=32, init_scale=1.0
    )
    obs = torch.randn(7, 5)
    mirrored_in = obs[:, oi] * osg
    torch.testing.assert_close(
        actor(mirrored_in), actor(obs)[:, ai], atol=1e-6, rtol=1e-6
    )
    assert bool((actor.explore(obs[:4]).abs() <= 1.0).all())


@pytest.mark.tier1
def test_mirror_batch_reflects_observations_and_actions_only() -> None:
    mirror = _map().tensors("cpu")
    batch = {
        "observations": torch.arange(10.0).view(2, 5),
        "actions": torch.arange(6.0).view(2, 3),
        "next": {
            "observations": torch.arange(10.0, 20.0).view(2, 5),
            "rewards": torch.tensor([1.0, 2.0]),
            "dones": torch.tensor([0, 1]),
            "truncations": torch.tensor([0, 0]),
            "effective_n_steps": torch.tensor([3.0, 1.0]),
        },
    }
    out = mirror_batch(batch, mirror)
    assert out["observations"].shape == (4, 5)
    assert out["observations"][2].tolist() == [1.0, 0.0, -2.0, 4.0, 3.0]
    assert out["actions"][2].tolist() == [1.0, 0.0, 2.0]
    assert out["next"]["rewards"].tolist() == [1.0, 2.0, 1.0, 2.0]
    assert out["next"]["dones"].tolist() == [0, 1, 0, 1]


@pytest.mark.tier2
def test_training_with_a_map_runs_and_checks_dimensions(tmp_path: Path) -> None:
    # The elbow has no left-right symmetry: the identity map is a valid map that exercises the wiring.
    n_obs, n_act = 9, 6
    MirrorMap(np.arange(n_obs), np.ones(n_obs), np.arange(n_act)).save(
        tmp_path / "id.npz"
    )
    cfg = TD3Config(
        env_id=ELBOW,
        run_dir=tmp_path / "run",
        num_envs=2,
        max_global_steps=30,
        learning_starts=10,
        batch_size=32,
        buffer_size=64,
        eval_episodes=0,
        log_every=0,
        export_onnx=False,
        mirror_map=tmp_path / "id.npz",
    )
    assert train_td3(cfg)["updates"] == 2 * 20
    MirrorMap(np.arange(4), np.ones(4), np.arange(6)).save(tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="mirror_map is for"):
        train_td3(TD3Config(**{**cfg.__dict__, "mirror_map": tmp_path / "bad.npz"}))
