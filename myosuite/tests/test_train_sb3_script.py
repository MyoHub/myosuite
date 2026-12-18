# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Smoke test of the CPU training script ``scripts/train_sb3.py``."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.tier2

pytest.importorskip("stable_baselines3")

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "train_sb3.py"


def _load():
    spec = importlib.util.spec_from_file_location("train_sb3", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_sb3"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_train_sb3_saves_a_loadable_policy(tmp_path: Path, algo: str) -> None:
    train_sb3 = _load()
    out = tmp_path / "model"
    zip_path = train_sb3.main(
        [
            "myoFingerReachFixed-v0",
            "--algo",
            algo,
            "--timesteps",
            "300" if algo == "sac" else "256",
            "--eval-episodes",
            "1",
            "--out",
            str(out),
        ]
    )
    assert zip_path == tmp_path / "model.zip" and zip_path.is_file()
    model = train_sb3.ALGOS[algo].load(zip_path)
    assert model.action_space.shape[0] > 0


def test_train_sb3_saves_snapshots_for_a_mixture(tmp_path: Path) -> None:
    from myosuite.utils.checkpoint_utils import find_vec_normalize
    from myosuite.utils.policy_mixture import select_snapshots

    train_sb3 = _load()
    out = tmp_path / "model"
    argv = ["myoFingerReachFixed-v0", "--timesteps", "256", "--eval-episodes", "0"]
    train_sb3.main([*argv, "--normalize", "--snapshot-freq", "64", "--out", str(out)])
    # PPO collects 2048 steps per update, so the run is 2048 steps long
    snapshots = select_snapshots(tmp_path / "model_snapshots", 2, last=0.5)
    assert [p.name for p in snapshots] == [
        "model_1088_steps.zip",
        "model_2048_steps.zip",
    ]
    assert find_vec_normalize(snapshots[0]).name == "model_vecnormalize_1088_steps.pkl"
    # the snapshots run as a mixture through the existing loader, each with its own normaliser
    from myosuite import make_env
    from myosuite.utils.checkpoint_utils import load_policy
    from myosuite.utils.policy_mixture import PolicyMixture

    env = make_env("myoFingerReachFixed-v0")
    mixture = PolicyMixture(
        [load_policy(env, p, strict=True) for p in snapshots], seed=0
    )
    obs, _ = env.reset(seed=0)
    drawn = mixture.index.copy()
    for _ in range(
        3
    ):  # within an episode the snapshot stays; it is redrawn when the episode ends
        obs, _, terminated, truncated, _ = env.step(mixture(obs))
        assert (mixture.index == drawn).all()
        if terminated or truncated:
            mixture.redraw()
            obs, _ = env.reset()


def test_a_second_run_to_the_same_path_does_not_mix_with_the_first(
    tmp_path: Path,
) -> None:
    from myosuite import make_env
    from myosuite.utils.checkpoint_utils import load_policy

    train_sb3 = _load()
    env_id = "myoElbowPose1D6MRandom-v0"
    argv = [env_id, "--algo", "sac", "--eval-episodes", "0"]
    argv += ["--out", str(tmp_path / "model")]
    snapshots = ["--snapshot-freq", "2"]
    train_sb3.main([*argv, *snapshots, "--normalize", "--timesteps", "8"])

    def written() -> dict[Path, int]:
        return {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}

    second = [*argv, "--seed", "1", "--timesteps", "4"]
    first = written()
    with pytest.raises(SystemExit, match="earlier run"):
        train_sb3.main([*second, *snapshots])
    assert written() == first

    # without snapshots the policy is replaced, and the first run's statistics with it
    path = train_sb3.main(second)
    env = make_env(env_id)
    obs, _ = env.reset(seed=3)
    expected, _ = train_sb3.SAC.load(path).predict(obs, deterministic=True)
    action = load_policy(env, path, strict=True)(obs)
    np.testing.assert_allclose(action, expected, atol=1e-5)
    env.close()
