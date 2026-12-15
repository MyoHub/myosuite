# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""SuperMimic muscle geometry on joint and site paths."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier1

_MODEL = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <site name="base" pos="0.2 0.3 0"/>
    <body name="link">
      <joint name="slide" type="slide" axis="1 0 0" range="-1 1"/>
      <joint name="hinge" range="-1 1"/>
      <geom size="0.1"/>
      <site name="tip" pos="0.1 0 0"/>
    </body>
  </worldbody>
  <equality>
    <joint joint1="slide" joint2="hinge" polycoef="0 0.5 0.25 0 0"/>
  </equality>
  <tendon>
    <spatial name="path"><site site="base"/><site site="tip"/></spatial>
    <fixed name="sum"><joint joint="hinge" coef="-0.05"/><joint joint="slide" coef="0.2"/></fixed>
    <fixed name="single"><joint joint="hinge" coef="-0.03"/></fixed>
  </tendon>
  <actuator>
    <muscle name="spatial" tendon="path" lengthrange="0.1 0.9" force="20"/>
    <motor name="motor" joint="hinge"/>
    <muscle name="combined" tendon="sum" lengthrange="-0.1 0.2" force="20"/>
    <muscle name="direct" tendon="single" lengthrange="-0.03 0.03" force="20"/>
  </actuator>
</mujoco>
"""


@pytest.mark.parametrize("ids", [[3, 0, 2], [2, 3]])
def test_fixed_tendon_geometry(ids: list[int]) -> None:
    """Match MuJoCo in selected muscle order and differentiate the joint coupling."""
    from myosuite.physics.joint_coupling import project_joint_couplings
    from supermimic.muscle_geometry import MuscleGeometry

    model = mujoco.MjModel.from_xml_string(_MODEL)
    geometry = MuscleGeometry(model, "cpu", dtype=torch.float64, muscle_ids=ids)
    q = torch.tensor([[0.2], [-0.1]], dtype=torch.float64, requires_grad=True)
    qd = torch.tensor([[-0.3], [0.4]], dtype=torch.float64, requires_grad=True)
    lengths, rates = geometry.length_velocity(q, qd)
    data = mujoco.MjData(model)
    for i in range(len(q)):
        data.joint("hinge").qpos[:] = q[i].item()
        data.joint("hinge").qvel[:] = qd[i].item()
        project_joint_couplings(geometry.kin.info.couplings, data.qpos, data.qvel)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(
            lengths[i].detach(), data.actuator_length[ids], atol=1e-12
        )
        np.testing.assert_allclose(
            rates[i].detach(), data.actuator_velocity[ids], atol=1e-12
        )

    # The sum is -0.05 q + 0.2 (0.5 q + 0.25 q**2).
    for values, state in ((lengths, q), (rates, qd)):
        (grad,) = torch.autograd.grad(values[:, ids.index(2)].sum(), state)
        torch.testing.assert_close(grad, 0.05 + 0.1 * q.detach())
