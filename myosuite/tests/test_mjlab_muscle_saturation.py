# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""``muscle_saturation`` metric of the mjlab muscle tasks (MyoHub/myosuite#566)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier2

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

from myosuite.envs.myo.backends.mjlab import list_mjlab_tasks  # noqa: E402
from myosuite.envs.myo.backends.mjlab.register_mjlab_tasks import (  # noqa: E402
    _make_elbow_env_cfg,
)
from myosuite.envs.myo.backends.mjlab.tasks.mdp.action_map import (  # noqa: E402
    apply_action_map,
)
from myosuite.envs.myo.backends.mjlab.tasks.mdp.saturation import (  # noqa: E402
    SATURATION_TERM,
    add_muscle_saturation_metric,
    saturated_muscle_share,
)
from myosuite.envs.myo.backends.mjlab.tasks.registration import (  # noqa: E402
    rebuild_twin_cfg,
)
from myosuite.tests.support.optional_deps import (  # noqa: E402
    require_musclemimic_models,
)
from myosuite.tests.test_mjlab_mimic_reset_termination import (  # noqa: E402
    _register_full_body_sar,
)
from myosuite.utils.action_map import DynSyn, DynSynGroups  # noqa: E402

_KEY = f"Episode_Metrics/{SATURATION_TERM}"
_ELBOW = "myoElbowPose1D6MRandom-v0"
# Actions of the first six muscles; every other muscle gets 0.5 (never saturated).
_ACTIONS = (-0.5, -0.1, 0.0, 0.5, 1.0, 2.0)
# Saturated among _ACTIONS. Sigmoid bounds are 0.5 -+ ln(19) / 5 = (-0.089, 1.089),
# the clamp to [-1, 1] lowers the upper one to 1; identity bounds are (0.05, 0.95).
_SIGMOID, _SIGMOID_CLAMPED, _IDENTITY = 3, 4, 5


def _builder(mode: str) -> ManagerBasedRlEnvCfg:
    """Elbow config of ``MyoMuscleActivationAction`` in action mode *mode*."""
    cfg = _make_elbow_env_cfg()
    cfg.actions["muscles"].action_mode = mode
    add_muscle_saturation_metric(cfg)
    return cfg


_CASES = {
    # The exo motor column must not count.
    "twin-sigmoid": (
        lambda: load_env_cfg("myoElbowPose1D6MExoRandom-v0"),
        _SIGMOID_CLAMPED,
    ),
    "twin-identity": (lambda: load_env_cfg("myoLegWalk-v0"), _IDENTITY),
    # normalize_act=False: the action is the ctrl.
    "twin-unnormalized": (lambda: load_env_cfg("myoFullBodyWaypoint-v0"), _IDENTITY),
    "builder-sigmoid": (lambda: _builder("sigmoid"), _SIGMOID),
    "builder-direct": (lambda: _builder("direct"), _IDENTITY),
    "builder-excitation": (lambda: _builder("excitation"), _IDENTITY),
    # The pelvis position columns must not count.
    "table-tennis": (
        lambda: load_env_cfg("myoChallengeTableTennisP0-v0"),
        _SIGMOID_CLAMPED,
    ),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_known_actions_give_the_known_share(case: str) -> None:
    make_cfg, saturated = _CASES[case]
    cfg = make_cfg()
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    (name,) = env.action_manager.active_terms
    term = env.action_manager.get_term(name)
    cols = getattr(term, "_muscle_cols", torch.arange(term.action_dim))
    actions = torch.full((2, term.action_dim), 5.0)
    actions[:, cols] = 0.5
    actions[0, cols[:6]] = torch.tensor(_ACTIONS)
    env.action_manager.process_action(actions)
    torch.testing.assert_close(
        saturated_muscle_share(env), torch.tensor([saturated / len(cols), 0.0])
    )
    env.step(actions)
    log = env.reset()[1]["log"]
    assert float(log[_KEY]) == pytest.approx(saturated / len(cols) / 2)
    env.close()


def test_action_map_counts_the_muscle_commands() -> None:
    cfg = load_env_cfg(_ELBOW)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device="cpu")
    ids = env.scene[cfg.actions["muscles"].entity_name].indexing.ctrl_ids
    names = [env.sim.mj_model.actuator(int(i)).name.split("/")[-1] for i in ids]
    env.close()
    groups = DynSynGroups(groups=[[0, 1, 2, 3], [4, 5]], muscle_names=names)
    apply_action_map(cfg, DynSyn(groups, 0, 0, 0))
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    env.action_manager.process_action(torch.tensor([[2.0, 0.5]]))
    torch.testing.assert_close(saturated_muscle_share(env), torch.tensor([4 / 6]))
    env.close()


def test_registered_tasks_log_the_metric() -> None:
    assert all(SATURATION_TERM in load_env_cfg(t).metrics for t in list_mjlab_tasks())
    assert SATURATION_TERM in load_env_cfg(_ELBOW, play=True).metrics
    assert SATURATION_TERM in rebuild_twin_cfg(_ELBOW).metrics


def test_task_without_muscles_reports_zero() -> None:
    cfg = load_env_cfg("motorFingerPoseRandom-v0")
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    env.step(torch.ones((2, env.action_manager.total_action_dim)))
    torch.testing.assert_close(saturated_muscle_share(env), torch.zeros(2))
    env.close()


def test_sar_task_counts_the_synergy_excitations() -> None:
    require_musclemimic_models()
    # Registered through a foreign function, as the tutorials do with mjlab's own.
    cfg = _register_full_body_sar(None)["play_env_cfg"]
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    env.step(torch.zeros(1, env.action_manager.total_action_dim))
    excitations = env.action_manager.get_term("muscles")._processed_actions
    saturated = (excitations <= 0.05) | (excitations >= 0.95)
    assert saturated.any() and not saturated.all()
    torch.testing.assert_close(saturated_muscle_share(env), saturated.float().mean(-1))
    assert _KEY in env.reset()[1]["log"]
    env.close()


def _rollout(with_metric: bool) -> list:
    cfg = load_env_cfg(_ELBOW)
    cfg.scene.num_envs = 3
    cfg.seed = 0
    cfg.episode_length_s = 5 * cfg.decimation * cfg.sim.mujoco.timestep
    if not with_metric:
        del cfg.metrics[SATURATION_TERM]
    env = ManagerBasedRlEnv(cfg, device="cpu")
    out = [env.reset()[0]]
    generator = torch.Generator().manual_seed(0)
    for _ in range(12):  # crosses two time-outs
        actions = torch.randn((3, 6), generator=generator)
        out.append(env.step(actions)[:4])
    env.close()
    return out


def test_metric_does_not_change_the_rollout() -> None:
    with_metric, without = _rollout(True), _rollout(False)
    for key, value in with_metric[0].items():
        assert torch.equal(value, without[0][key])
    for a, b in zip(with_metric[1:], without[1:]):
        for group, value in a[0].items():
            assert torch.equal(value, b[0][group])
        for x, y in zip(a[1:], b[1:]):
            assert torch.equal(x, y)
