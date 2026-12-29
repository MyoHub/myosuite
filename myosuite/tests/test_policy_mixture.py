# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Mixtures of policy snapshots (``myosuite.utils.policy_mixture``) and their use in the scripts."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from myosuite.utils.checkpoint_manifest import write_manifest
from myosuite.utils.checkpoint_utils import find_vec_normalize, snapshot_step
from myosuite.utils.policy_mixture import PolicyMixture, select_snapshots

pytestmark = pytest.mark.tier1

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("pattern", ["model_{}.pt", "model_{}_steps.zip"])
def test_snapshots_are_spread_over_the_last_part_of_the_run(
    tmp_path: Path, pattern: str
) -> None:
    for step in range(100, 1100, 100):
        (tmp_path / pattern.format(step)).write_bytes(b"")
    for other in (
        "model.zip",
        "model_vecnormalize_900_steps.pkl",
        "events.out",
        "best_2000.pt",
    ):
        (tmp_path / other).write_bytes(b"")
    names = [p.name for p in select_snapshots(tmp_path, 3, last=0.5)]
    assert names == [pattern.format(s) for s in (600, 800, 1000)]
    assert select_snapshots(tmp_path, 1) == [tmp_path / pattern.format(1000)]
    names = [p.name for p in select_snapshots(tmp_path, 2, last=0.5, until=800)]
    assert names == [pattern.format(s) for s in (500, 800)]
    assert len(select_snapshots(tmp_path, 10, last=1.0)) == 10
    with pytest.raises(ValueError, match="5 snapshots"):
        select_snapshots(tmp_path, 6, last=0.5)
    with pytest.raises(ValueError, match="last"):
        select_snapshots(tmp_path, 2, last=0.0)


def test_only_a_snapshot_name_has_a_step() -> None:
    assert snapshot_step(Path("run.v1_4000_steps.zip")) == 4000
    assert snapshot_step(Path("model_400.pt")) == 400
    for other in ("best_400.pt", "model_best.pt", "model_best_400.pt", "model_400.zip"):
        assert snapshot_step(Path(other)) is None


def test_a_snapshot_finds_its_own_normaliser(tmp_path: Path) -> None:
    snapshot = tmp_path / "model_400_steps.zip"
    for name in ("vecnormalize.pkl", "model_vecnormalize_400_steps.pkl"):
        (tmp_path / name).write_bytes(b"")
        assert find_vec_normalize(snapshot) == tmp_path / name


def test_each_env_is_run_by_its_own_policy() -> None:
    policies = [lambda obs, k=k: obs * 0 + k for k in range(3)]
    mixture = PolicyMixture(policies, n_envs=600, seed=1)
    obs = np.ones((600, 2))
    actions = mixture.apply(lambda p, o: p(o), obs)
    np.testing.assert_array_equal(actions[:, 0], mixture.index)
    assert np.bincount(mixture.index, minlength=3).min() > 150  # uniform draws
    before = mixture.index.copy()
    mixture.redraw([0, 1, 2])
    mixture.redraw([])  # no episode ended
    np.testing.assert_array_equal(mixture.index[3:], before[3:])
    single = PolicyMixture(policies, seed=2)
    assert single(np.ones(2))[0] == single.index[0]
    with pytest.raises(ValueError, match="at least one"):
        PolicyMixture([])
    with pytest.raises(ValueError, match="apply"):
        PolicyMixture(policies, n_envs=2)(np.ones((2, 2)))


def test_the_mixture_runs_on_torch() -> None:
    torch = pytest.importorskip("torch")
    policies = [lambda obs, k=k: obs[:, :1] * 0 + k for k in range(2)]
    mixture = PolicyMixture(policies, n_envs=8, seed=3)
    actions = mixture.apply(lambda p, o: p(o), torch.ones(8, 3))
    assert isinstance(actions, torch.Tensor) and actions.shape == (8, 1)
    np.testing.assert_array_equal(actions[:, 0].numpy(), mixture.index)


@pytest.mark.tier2
@pytest.mark.parametrize(
    "name, mixed",
    [
        (".", ["model_300.pt", "model_400.pt"]),
        ("model_200.pt", ["model_150.pt", "model_200.pt"]),
        ("model_best.pt", None),  # a copy of model_200.pt
    ],
)
def test_the_evaluation_script_mixes_the_snapshots_up_to_the_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    name: str,
    mixed: list[str] | None,
) -> None:
    """A name without an iteration gives no upper bound, so it is refused."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tyro")
    from myosuite import make_env
    from myosuite.utils import rslrl_policy

    env_id = "myoElbowPose1D6MRandom-v0"
    env = make_env(env_id)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    env.close()
    for k, step in enumerate((100, 150, 200, 300, 400)):
        actor = {
            "mlp.0.weight": torch.zeros(4, obs_dim),
            "mlp.0.bias": torch.zeros(4),
            "mlp.2.weight": torch.zeros(act_dim, 4),
            "mlp.2.bias": torch.full((act_dim,), k / 4),
        }
        state = {"actor_state_dict": actor, "iter": step}
        torch.save(state, tmp_path / f"model_{step}.pt")
    shutil.copy(tmp_path / "model_200.pt", tmp_path / "model_best.pt")
    loaded: list[str] = []
    load = rslrl_policy.load_rslrl_policy

    def recording(path: Path, *args: object, **kwargs: object) -> object:
        loaded.append(Path(path).name)
        return load(path, *args, **kwargs)

    monkeypatch.setattr(rslrl_policy, "load_rslrl_policy", recording)
    script = _load("eval_mjlab_policy")
    argv = [env_id, "--checkpoint", str(tmp_path / name), "--mixture", "2"]
    monkeypatch.setattr(sys, "argv", ["eval_mjlab_policy.py", *argv, "--episodes", "4"])
    if mixed is None:
        with pytest.raises(SystemExit, match="model_best.pt .* iteration"):
            script.main()
        assert not loaded
        return
    script.main()
    assert loaded == mixed
    assert "episodes: 4" in capsys.readouterr().out


@pytest.mark.tier2
@pytest.mark.parametrize("count", ["2", "5"])
@pytest.mark.parametrize("name", [".", "model_4_steps.zip"])
def test_the_evaluation_script_names_the_loader_for_sb3_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, count: str
) -> None:
    """The format is refused before the files are read or counted."""
    pytest.importorskip("torch")
    pytest.importorskip("tyro")
    for step in (2, 4):
        (tmp_path / f"model_{step}_steps.zip").write_bytes(b"")
    script = _load("eval_mjlab_policy")
    checkpoint = str(tmp_path / name)
    argv = ["myoElbowPose1D6MRandom-v0", "--checkpoint", checkpoint, "--mixture", count]
    monkeypatch.setattr(sys, "argv", ["eval_mjlab_policy.py", *argv])
    with pytest.raises(
        (SystemExit, FileNotFoundError), match="checkpoint_utils.load_policy"
    ):
        script.main()


@pytest.mark.tier2
@pytest.mark.parametrize(
    ("env_id", "recorded", "expected"),
    [
        ("myoLegWalk-v0", {}, 0),
        ("myoLegWalk-v0", {"scales": {"femur_r": 1.08}}, 1),
        ("myoUnregistered-v0", {"contract": {"obs_shape": [3]}}, 0),
    ],
    ids=["nominal", "scaled", "no CPU env"],
)
def test_the_evaluation_script_warns_about_the_policy_of_a_scaled_subject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_id: str,
    recorded: dict[str, Any],
    expected: int,
) -> None:
    """The script builds the nominal body, so a policy of that body gives no warning."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tyro")
    write_manifest(tmp_path, env_id, **recorded)
    torch.save({}, tmp_path / "model_100.pt")
    script = _load("eval_mjlab_policy")
    monkeypatch.setattr(script, "evaluate_mjlab", lambda *args: None)
    argv = [env_id, "--checkpoint", str(tmp_path), "--backend", "mjlab"]
    monkeypatch.setattr(sys, "argv", ["eval_mjlab_policy.py", *argv])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        script.main()
    found = [w for w in caught if "built for the nominal body" in str(w.message)]
    assert len(found) == expected


def test_one_policy_for_all_envs_gets_the_observations_as_they_are() -> None:
    """The evaluation of a single checkpoint: no gather and scatter of the batch."""
    seen = []
    mixture = PolicyMixture(["only"], n_envs=3)
    obs = np.zeros((3, 2))
    out = mixture.apply(lambda policy, o: seen.append(o) or o + 1.0, obs)
    assert seen[0] is obs and out.shape == (3, 2)
