# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Guard against bodies that run on other muscles than their own.

Bodies of ``myo_sim`` 0.2 use MuJoCo's built-in muscles. Later generations keep the
parameters of their own muscle model in ``actuator_user`` and compute the forces in
``myo_sim``; MuJoCo's muscles are then only a stand-in, which an env would use silently.
"""

from __future__ import annotations

import functools
import importlib.util

import mujoco
import numpy as np

_MIN_RECORD_FIELDS = 11


def has_muscle_records(model: mujoco.MjModel) -> bool:
    """Whether *model* carries the muscle parameters of ``myo_sim`` 0.3 or later."""
    return (
        model.nu > 0
        and model.nuser_actuator >= _MIN_RECORD_FIELDS
        and bool(np.isin(model.actuator_user[:, 0], (1.0, 2.0)).any())
    )


@functools.cache
def _muscles_of_small_models() -> tuple[frozenset[str], ...]:
    """Muscles of the models myo_sim keeps on MuJoCo's muscles (elbow, finger, OSL)."""
    import myo_sim  # type: ignore[import-untyped]

    return tuple(
        frozenset(
            actuator.name
            for actuator in myo_sim.load_spec(name).actuators
            if actuator.dyntype == mujoco.mjtDyn.mjDYN_MUSCLE
        )
        for name in myo_sim.REGISTRY
    )


def lacks_muscle_records(model: mujoco.MjModel) -> bool:
    """Whether the installed ``myo_sim`` has its own muscles for *model* that it misses.

    ``myo_sim.load_spec`` adds them when it composes a body; the XML files lack them.
    """
    muscles = np.flatnonzero(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE)
    if muscles.size == 0 or has_muscle_records(model):
        return False
    try:
        from myo_sim.build.compliant import load_table  # type: ignore[import-not-found]
    except ImportError:  # myo_sim 0.2: MuJoCo's muscles are the right ones
        return False
    fitted = load_table()["passive"]
    names = {model.actuator(int(i)).name.split("/")[-1] for i in muscles}
    if any(name.removesuffix("_r").removesuffix("_l") not in fitted for name in names):
        return False
    return names not in _muscles_of_small_models()


# Finger muscles that myo_sim 0.3 renamed and refitted.
_FINGER_MUSCLES_OF_0_2 = frozenset(
    f"{muscle}{digit}" for muscle in ("RI", "LU_RB", "UI_UB") for digit in range(2, 6)
)


def has_hand_of_myo_sim_0_2(model: mujoco.MjModel) -> bool:
    """Whether *model* has the hand of ``myo_sim`` 0.2 (not a MuscleMimic body)."""
    names = {model.actuator(i).name.split("/")[-1] for i in range(model.nu)}
    return _FINGER_MUSCLES_OF_0_2 <= {name.removesuffix("_r") for name in names} and (
        not any(name.endswith("_left") for name in names)
    )


def _has_later_myo_sim() -> bool:
    """Whether ``myo_sim`` 0.3 or later is installed, with muscles of its own."""
    return importlib.util.find_spec("myo_sim.build.compliant") is not None


def check_muscle_model(model: mujoco.MjModel) -> None:
    """Raise if MuJoCo's muscles would silently replace those of *model*'s body.

    Raises:
        NotImplementedError: If the body has the muscles of a later ``myo_sim``.
        ValueError: If it was loaded from an XML file of such a ``myo_sim``, or if such a
            ``myo_sim`` is installed and the body has the hand of ``myo_sim`` 0.2.
    """
    if has_hand_of_myo_sim_0_2(model) and _has_later_myo_sim():
        raise ValueError(
            "This task runs on the hand of myo_sim 0.2 and is not adapted to the "
            "bodies of the installed myo_sim 0.3. Install myo-sim 0.2, or use a newer version "
            "of the task."
        )
    if has_muscle_records(model):
        raise NotImplementedError(
            "This body comes with the muscle model of myo_sim 0.3, which this MyoSuite "
            "version cannot simulate: MuJoCo's muscles would silently replace it. "
            "Install myo-sim 0.2."
        )
    if lacks_muscle_records(model):
        raise ValueError(
            "This body was loaded from an XML file of myo_sim 0.3 or later and has "
            "MuJoCo's muscles instead of its own. Build it with ModelBuilder.from_myo_sim "
            "(myo_sim.load_spec)."
        )
