# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""A body never runs on other muscles than its own without an error."""

from __future__ import annotations

import sys
import types

import mujoco
import pytest

from myosuite import make_env
from myosuite.core.model_builder import build_from_recipe, myo_sim_body
from myosuite.physics import muscle_model
from myosuite.physics.muscle_model import check_muscle_model

pytestmark = pytest.mark.tier1


def _elbow(records: bool) -> mujoco.MjModel:
    spec = myo_sim_body("myoelbow")
    if records:
        for actuator in spec.actuators:
            actuator.userdata = [1.0] + [0.1] * 10
    return spec.compile()


def test_muscles_of_myo_sim_0_2_pass() -> None:
    check_muscle_model(_elbow(records=False))
    check_muscle_model(build_from_recipe("motor_finger")[0])


def test_muscles_of_a_later_myo_sim_raise() -> None:
    with pytest.raises(NotImplementedError, match="would silently replace it"):
        check_muscle_model(_elbow(records=True))


@pytest.fixture
def later_myo_sim(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``myo_sim`` with its own muscles for the legs, the hand and the elbow."""
    bodies = [myo_sim_body(name) for name in ("myolegs", "myohand_r", "myoelbow")]
    names = {a.name.removesuffix("_r") for spec in bodies for a in spec.actuators}
    module = types.ModuleType("myo_sim.build.compliant")
    module.load_table = lambda: {
        "passive": {name.removesuffix("_l"): {} for name in names}
    }
    monkeypatch.setitem(sys.modules, "myo_sim.build.compliant", module)
    monkeypatch.setattr(muscle_model, "_has_later_myo_sim", lambda: True)


def test_file_of_a_later_myo_sim_raises(later_myo_sim: None) -> None:
    with pytest.raises(ValueError, match="from_myo_sim"):
        check_muscle_model(myo_sim_body("myolegs").compile())
    check_muscle_model(_elbow(records=False))  # it keeps MuJoCo's muscles


@pytest.mark.parametrize(
    "env_id",
    [
        "myoChallengeBaodingP1-v1",
        "myoChallengeBimanual-v0",
        "myoChallengeDieReorientP1-v0",
        "myoHandKeyTurnFixed-v0",
        "myoHandObjHoldFixed-v0",
        "myoHandPenTwirlFixed-v0",
        "myoFatiHandKeyTurnFixed-v0",
    ],
)
def test_tasks_on_the_old_hand_raise(env_id: str, later_myo_sim: None) -> None:
    """They would run, and old policies would load, on a hand without its muscles."""
    with pytest.raises(ValueError, match="hand of myo_sim 0.2"):
        make_env(env_id)


def test_musclemimic_body_passes(later_myo_sim: None) -> None:
    pytest.importorskip("musclemimic_models")
    make_env("myoMimicBimanual-v0").close()


def test_make_env_checks_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(muscle_model, "has_muscle_records", lambda model: True)
    with pytest.raises(NotImplementedError):
        make_env("myoElbowPose1D6MRandom-v0")


def test_cut_body_is_the_same_hand() -> None:
    """A body cut out of a composition keeps its muscles, tendons and couplings."""
    whole = myo_sim_body("myohand_r").compile()
    hand = myo_sim_body("myohand_r", "myoarm_r_root").compile()
    assert hand.nbody < whole.nbody and hand.nmesh < whole.nmesh
    assert (hand.nq, hand.nu, hand.ntendon, hand.neq) == (
        whole.nq,
        whole.nu,
        whole.ntendon,
        whole.neq,
    )
    for model in (whole, hand):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        model_lengths = {
            model.actuator(i).name: data.actuator_length[i] for i in range(model.nu)
        }
        if model is whole:
            expected = model_lengths
    assert model_lengths == pytest.approx(expected, abs=1e-12)
