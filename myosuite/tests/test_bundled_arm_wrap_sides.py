# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""TMAJ and LAT2 of the bundled arm take the same path on MuJoCo 3 and 4.

MuJoCo 4 chooses the side of a tendon wrap by a new rule. The reference lengths are those of MuJoCo 3.11.0 with the
side sites of MyoSuite 3.2.0.
"""

from __future__ import annotations

from collections.abc import Iterator

import mujoco
import pytest
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

from myosuite import make_env
from myosuite.envs.gymnasium_env import MyoGymnasiumEnv

pytestmark = pytest.mark.tier1

JOINTS = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion", "pro_sup")
TENDONS = ("TMAJ_tendon", "LAT2_tendon")
# Joint angles (rad): tendon lengths (m)
REFERENCE = {
    (0.0, 0.0, 0.0, 0.0, 0.0): (0.1564957, 0.3113068),
    (0.5, 0.6, 0.2, 1.0, -1.2): (0.1692569, 0.3140651),
    (1.0, 1.0, -0.4, 1.5, 1.2): (0.1917138, 0.3380519),
    (-0.5, 0.8, 0.5, 0.6, 0.6): (0.1593675, 0.2982077),
    (1.4, 1.5, 0.0, 2.0, -0.6): (0.2057322, 0.3563843),
    (0.0, 0.3, -0.8, 1.2, 1.5): (0.1676270, 0.3177471),
}


@pytest.fixture(scope="module")
def env() -> Iterator[MyoGymnasiumEnv]:
    env = make_env("myoChallengeBimanual-v0").unwrapped
    yield env
    env.close()


@pytest.mark.parametrize("posture", REFERENCE)
def test_lengths_match_mujoco_3(
    env: MyoGymnasiumEnv, posture: tuple[float, ...]
) -> None:
    model = env.model
    data = mujoco.MjData(model)
    for name, value in zip(JOINTS, posture, strict=True):
        data.joint(name).qpos[0] = value
    project_joint_couplings(JointCouplings.from_model(model), data.qpos)
    mujoco.mj_forward(model, data)
    lengths = [data.tendon(name).length[0] for name in TENDONS]
    assert lengths == pytest.approx(REFERENCE[posture], abs=1e-6)
