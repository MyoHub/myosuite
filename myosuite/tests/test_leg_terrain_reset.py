# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Ground clearance at the start of a terrain walk."""

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.envs.tasks.leg.walk.terrain import terrain_heights
from myosuite.physics.compliant_plant import has_dgf_actuators

pytestmark = pytest.mark.tier1


@pytest.mark.parametrize("terrain", ["Rough", "Hilly", "Stair"])
def test_terrain_uses_the_registered_pose(terrain: str) -> None:
    env = make_env(f"myoLeg{terrain}TerrainWalk-v0")
    try:
        walk = env.unwrapped
        m, d = walk.model, walk.data
        for seed in (0, 2) if terrain == "Rough" else (0,):
            env.reset(seed=seed)
            expected = terrain_heights(
                walk.terrain, walk.variant, np.random.default_rng(seed)
            )
            np.testing.assert_array_equal(m.hfield_data, expected.astype(np.float32))
            if not has_dgf_actuators(m):
                np.testing.assert_array_equal(d.qpos[:7], m.key_qpos[2, :7])
                np.testing.assert_array_equal(d.qvel[:6], m.key_qvel[2, :6])
                continue

            pose = m.key("standing").qpos
            np.testing.assert_array_equal(d.qpos[:2], pose[:2])
            np.testing.assert_allclose(d.qpos[3:], pose[3:], atol=1e-9)
            np.testing.assert_array_equal(d.qvel, 0.0)
            flat = mujoco.MjData(m)
            flat.qpos[:] = pose
            mujoco.mj_kinematics(m, flat)
            floor = m.geom("floor").id
            clearance = min(
                mujoco.mj_geomDistance(m, flat, g, floor, 1.0, None)
                for g in range(m.ngeom)
                if m.geom_bodyid[g] and m.geom_contype[g]
            )
            assert clearance > 0
            ground = np.isin(d.contact.geom[:, 0], (floor, m.geom("terrain").id))
            assert d.contact.dist[ground].min() == pytest.approx(clearance, abs=1e-7)
    finally:
        env.close()
