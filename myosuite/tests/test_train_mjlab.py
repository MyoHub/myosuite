# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``scripts/train_mjlab.py`` helpers that need no training run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.tier1

torch = pytest.importorskip("torch")


class _SuccessStream:
    """Stand-in for the wrapped eval env: env *i* ends an episode every ``lengths[i]``
    steps, with final-step ``success`` metric ``successes[i]``."""

    def __init__(self, lengths: list[int], successes: list[float], horizon: int):
        self.num_envs = len(lengths)
        self.device = "cpu"
        self.max_episode_length = horizon
        self.unwrapped = self
        self.metrics_manager = self
        self._lengths = torch.tensor(lengths)
        self._successes = torch.tensor(successes)
        self.reset()

    def reset(self) -> None:
        self._t = torch.zeros(self.num_envs, dtype=torch.long)

    def get_observations(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 1)

    def step(self, _actions: torch.Tensor) -> tuple:
        self._t += 1
        dones = self._t >= self._lengths
        self._t[dones] = 0
        return self.get_observations(), torch.zeros(self.num_envs), dones.long(), {}

    def get_active_iterable_terms(self, env_idx: int) -> list:
        return [("success", [float(self._successes[env_idx])])]


def test_deterministic_success_counts_the_same_episodes_per_env() -> None:
    """96 envs succeed at the time limit, 4 fail at a tenth of it: 96 % per episode.

    Without a per-env cap, in the 2 x 100 evaluated steps the 4 fast failures add 20
    episodes each to the 2 of every other env (192 / 272 = 70.6 %), so
    ``--stop-on-success`` never fires.
    """
    pytest.importorskip("mjlab")
    from scripts.train_mjlab import deterministic_success

    horizon = 100
    env = _SuccessStream(
        lengths=[horizon // 10] * 4 + [horizon] * 96,
        successes=[0.0] * 4 + [1.0] * 96,
        horizon=horizon,
    )
    modes = []
    runner = SimpleNamespace(
        get_inference_policy=lambda device: lambda obs: torch.zeros(obs.shape[0], 1),
        alg=SimpleNamespace(train_mode=lambda: modes.append("train")),
    )

    assert deterministic_success(runner, env) == pytest.approx(0.96)
    assert modes == ["train"]


def test_cli_reports_wrong_model_series_before_the_backend_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI names the needed series even if the backend does not import with this one."""
    pytest.importorskip("mjlab")
    import sys

    from myosuite.core import registry
    from scripts import train_mjlab

    env_id = "myoLegWalk-v0"
    monkeypatch.setitem(registry._ENV_REGISTRY[env_id], "myo_sim_series", ("99.0",))
    monkeypatch.setitem(sys.modules, "myosuite.envs.myo.backends.mjlab", None)
    monkeypatch.setattr(sys, "argv", ["train_mjlab.py", env_id])
    with pytest.raises(ImportError, match="myo-sim==99"):
        train_mjlab.main()


def test_feature_args_become_wrapper_specs() -> None:
    from myosuite.utils.feature_cli import parse_feature_args

    specs, rest = parse_feature_args(
        [
            "--env.scene.num-envs",
            "8",
            "--feature",
            "fatigue",
            '--feature=motor-noise={"constant_std": 0.05}',
            "--feature",
            "sarcopenia",
            "--agent.max-iterations",
            "3",
        ]
    )
    assert rest == ["--env.scene.num-envs", "8", "--agent.max-iterations", "3"]
    assert [s.name for s in specs] == [
        "FatigueWrapper",
        "MotorNoiseWrapper",
        "SarcopeniaWrapper",
    ]
    assert specs[1].kwargs == {"motor_noise": {"constant_std": 0.05}}
    assert specs[2].kwargs == {}
    # a bare motor-noise uses the van Beers levels
    (noise,), _ = parse_feature_args(["--feature", "motor-noise"])
    assert noise.kwargs["motor_noise"] == {
        "signal_dependent_std": 0.103,
        "constant_std": 0.185,
    }


@pytest.mark.parametrize(
    "bad, message",
    [
        (["--feature", "nope"], "Unknown feature"),
        (["--feature", "fatigue=[1]"], "must be an object"),
        (["--feature", "fatigue={bad"], "invalid JSON"),
        (["--feature"], "needs a value"),
    ],
)
def test_bad_feature_args_raise(bad: list[str], message: str) -> None:
    from myosuite.utils.feature_cli import parse_feature_args

    with pytest.raises(ValueError, match=message):
        parse_feature_args(bad)


@pytest.mark.tier2
def test_train_config_from_task_applies_the_features() -> None:
    pytest.importorskip("mjlab")
    import sys
    from pathlib import Path

    import myosuite.envs.myo.backends.mjlab  # noqa: F401  (registers the twins)
    from myosuite.utils.feature_cli import parse_feature_args

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import train_mjlab

    env_id = "myoElbowPose1D6MRandom-v0"
    plain = train_mjlab.TrainConfig.from_task(env_id).env.actions["muscles"]
    assert not plain.muscle_fatigue and not plain.motor_noise.enabled

    features, _ = parse_feature_args(
        ["--feature", "fatigue", "--feature", 'motor-noise={"constant_std": 0.05}']
    )
    muscles = train_mjlab.TrainConfig.from_task(env_id, features).env.actions["muscles"]
    assert muscles.muscle_fatigue
    assert muscles.motor_noise.constant_std == 0.05


@pytest.mark.parametrize(
    ("num_envs", "num_steps", "warns"),
    [
        (1, 24, True),
        (16, 48, True),
        (512, 24, True),
        (1024, 24, False),
        (4096, 48, False),
    ],
)
def test_small_ppo_batch_warns(num_envs: int, num_steps: int, warns: bool) -> None:
    """16 envs x 48 steps (768 transitions/update) trains no walk baseline but used to pass silently."""
    pytest.importorskip("mjlab")
    from scripts.train_mjlab import small_batch_warning

    assert (small_batch_warning(num_envs, num_steps) is not None) == warns
