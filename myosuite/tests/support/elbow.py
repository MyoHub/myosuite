# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Elbow models for solver tests across provider generations."""

from __future__ import annotations

from importlib.util import find_spec

import mujoco

from myosuite import make_env

HAS_REDUCED_ELBOW = find_spec("myo_sim.build.elbow") is not None


def elbow_model() -> mujoco.MjModel:
    """Return the installed provider's elbow with one flexion coordinate."""
    if HAS_REDUCED_ELBOW:
        from myo_sim.build.elbow import build_elbow_spec

        return build_elbow_spec().compile()
    with make_env("myoElbowPose1D6MRandom-v0") as env:
        return env.unwrapped.model
