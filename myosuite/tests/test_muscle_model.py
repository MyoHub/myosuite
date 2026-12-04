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

from myosuite.core.model_builder import build_from_recipe, myo_sim_body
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


def test_file_of_a_later_myo_sim_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    hand = myo_sim_body("myohand_r", "myoarm_r_root").compile()
    elbow = _elbow(records=False)
    names = {model.actuator(i).name for model in (hand, elbow) for i in range(model.nu)}
    later = types.ModuleType("myo_sim.build.compliant")
    later.load_table = lambda: {
        "passive": {name.removesuffix("_r"): {} for name in names}
    }
    monkeypatch.setitem(sys.modules, "myo_sim.build.compliant", later)
    with pytest.raises(ValueError, match="from_myo_sim"):
        check_muscle_model(hand)
    check_muscle_model(elbow)  # a small model that keeps MuJoCo's muscles


def test_make_env_checks_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    from myosuite import make_env
    from myosuite.physics import muscle_model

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
