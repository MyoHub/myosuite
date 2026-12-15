# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Runtime bridge for ``myo_sim >= 0.3.0`` series-elastic tendons and DGF muscles.

On ``myo_sim 0.2.5`` (``v0`` models), ``model.nuser_actuator == 0`` and every
helper below is a zero-overhead no-op, preserving bit-exact legacy ``mj_step``
behavior. On ``myo_sim >= 0.3.0`` (``v1`` models carrying De Groote-Fregly user
markers ``KIND_DGF = 1.0`` or ``KIND_DGF_RIGID = 2.0``), these helpers size
``spec.nuserdata`` and dispatch CPU substeps through ``myo_sim.compliant``.
"""

from __future__ import annotations

import functools
import importlib.util
from typing import Any

import mujoco
import numpy as np

KIND_DGF_COMPLIANT = 1.0
KIND_DGF_RIGID = 2.0
_MIN_DGF_USER_FIELDS = 11


def has_dgf_actuators(model: mujoco.MjModel) -> bool:
    """Return True if *model* carries ``myo_sim >= 0.3.0`` DGF actuator metadata."""
    if int(model.nu) == 0 or int(model.nuser_actuator) < _MIN_DGF_USER_FIELDS:
        return False
    kinds = np.asarray(model.actuator_user[:, 0])
    return bool(np.any((kinds == KIND_DGF_COMPLIANT) | (kinds == KIND_DGF_RIGID)))


def has_compliant_tendons(model: mujoco.MjModel) -> bool:
    """Return True if *model* has explicit series-elastic fiber states (``KIND_DGF = 1``)."""
    if int(model.nu) == 0 or int(model.nuser_actuator) < _MIN_DGF_USER_FIELDS:
        return False
    return bool(np.any(np.asarray(model.actuator_user[:, 0]) == KIND_DGF_COMPLIANT))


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


def lacks_dgf_records(model: mujoco.MjModel) -> bool:
    """Return True if ``myo_sim`` fits DGF curves for these muscles but *model* has no records.

    ``myo_sim >= 0.3.0`` adds the records when it composes a body (``myo_sim.load_spec``);
    a body loaded from its XML file runs with MuJoCo's own muscles instead.
    """
    muscles = np.flatnonzero(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE)
    if muscles.size == 0 or has_dgf_actuators(model):
        return False
    try:
        from myo_sim.build.compliant import load_table  # type: ignore[import-not-found]
    except ImportError:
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


def has_v0_models() -> bool:
    """Check the pinned provider and detect newer source trees on PYTHONPATH."""
    import myo_sim

    return myo_sim.__version__ == "0.2.5" and not _has_later_myo_sim()


def check_muscle_model(model: mujoco.MjModel) -> None:
    """Raise if a task cannot run on the bodies of the installed ``myo_sim >= 0.3``.

    Its body has MuJoCo's muscles instead of its own, or it is the hand of ``myo_sim`` 0.2.
    """
    if has_hand_of_myo_sim_0_2(model) and _has_later_myo_sim():
        raise ValueError(
            "This task runs on the hand of myo_sim 0.2 and is not adapted to the "
            "bodies of the installed myo_sim 0.3. Install myo-sim 0.2, or use a newer version "
            "of the task."
        )
    if lacks_dgf_records(model):
        raise ValueError(
            "This body was loaded from an XML file of myo_sim 0.3 or later, so it has "
            "MuJoCo's muscles instead of its own. Use a model_recipe or "
            "myo_sim.load_spec."
        )


def detect_model_generation(model: mujoco.MjModel) -> str:
    """Classify *model* as ``'v1_compliant'``, ``'v1_rigid'``, or ``'v0'``."""
    if has_compliant_tendons(model):
        return "v1_compliant"
    if has_dgf_actuators(model):
        return "v1_rigid"
    return "v0"


def prepare_spec_for_plant(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Reserve ``userdata`` slots on *spec* when ``myo_sim.compliant`` is active."""
    max_act_user = max((len(a.userdata) for a in spec.actuators), default=0)
    if max_act_user > 0 and int(spec.nuser_actuator) >= 0:
        spec.nuser_actuator = max(int(spec.nuser_actuator), max_act_user)
    try:
        from myo_sim import compliant  # type: ignore[import-not-found]
    except ImportError:
        return spec
    size_fn = getattr(compliant, "size_userdata", None)
    if callable(size_fn):
        size_fn(spec)
    return spec


class CpuCompliantPlant:
    """Lazy CPU ``myo_sim.compliant.CompliantTendons`` plant wrapper for one ``MjModel``."""

    def __init__(self, model: mujoco.MjModel) -> None:
        from myo_sim import compliant  # type: ignore[import-not-found]

        self._compliant = compliant
        self._model = model
        self._plant = compliant.CompliantTendons(model, install=True)
        try:
            from myo_sim.build.hand_data import place_tendon_nodes  # type: ignore[import-not-found]

            self._place_nodes: Any = place_tendon_nodes
        except ImportError:
            self._place_nodes = None

    @property
    def plant(self) -> Any:
        return self._plant

    def reset_and_forward(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Equilibrate series-elastic fiber lengths after ``reset`` / state writes."""
        if data.userdata is not None and data.userdata.size > 0:
            data.userdata[:] = 0.0
        if self._place_nodes is not None:
            self._place_nodes(model, data)
        self._compliant.forward(model, data, self._plant)

    def forward(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Recompute derived quantities with active DGF/compliant force callbacks."""
        self._compliant.forward(model, data, self._plant)

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, nstep: int = 1) -> None:
        """Advance *nstep* substeps and refresh post-step derived quantities."""
        self._compliant.step(model, data, self._plant, int(nstep))
        self._compliant.forward(model, data, self._plant)


def get_or_attach_cpu_plant(
    owner: Any, model: mujoco.MjModel
) -> CpuCompliantPlant | None:
    """Return a cached :class:`CpuCompliantPlant` on *owner* if *model* uses DGF."""
    if not has_dgf_actuators(model):
        return None
    cached: tuple[mujoco.MjModel, CpuCompliantPlant] | None = getattr(
        owner, "_myosuite_compliant_plant", None
    )
    if cached is not None and cached[0] is model:
        return cached[1]
    plant = CpuCompliantPlant(model)
    owner._myosuite_compliant_plant = (model, plant)
    return plant


class CpuPhysics:
    """Steps a model with the muscles of its body, for code outside the envs.

    A plain ``mujoco.mj_step`` runs a body of ``myo_sim >= 0.3`` on MuJoCo's muscles. Every
    other model is stepped by MuJoCo alone::

        physics = CpuPhysics(model)
        data.qpos[:] = qpos
        physics.reset(data)
        physics.step(data, 5)

    Args:
        model: Compiled model. MuJoCo's forces of the muscles that ``myo_sim`` simulates are
            switched off in it.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._plant = CpuCompliantPlant(model) if has_dgf_actuators(model) else None

    def reset(self, data: mujoco.MjData) -> None:
        """``mj_forward`` after a reset or a new pose, the fibres at static equilibrium."""
        if self._plant is None:
            mujoco.mj_forward(self.model, data)
        else:
            self._plant.reset_and_forward(self.model, data)

    def forward(self, data: mujoco.MjData) -> None:
        """``mj_forward`` at the current fibre lengths."""
        if self._plant is None:
            mujoco.mj_forward(self.model, data)
        else:
            self._plant.forward(self.model, data)

    def step(self, data: mujoco.MjData, nstep: int = 1) -> None:
        """Advance *nstep* physics steps, then refresh every derived quantity."""
        if self._plant is None:
            mujoco.mj_step(self.model, data, nstep)
            mujoco.mj_forward(self.model, data)
        else:
            self._plant.step(self.model, data, nstep)
