# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjlab simulation hook: ``myo_sim.warp``'s muscles and fast tendon and force code."""

from __future__ import annotations

import warnings
from typing import Any

import mujoco

from myosuite.physics.compliant_plant import (
    lacks_dgf_records,
    prepare_spec_for_plant,
)

_MJLAB_HOOK_INSTALLED = False


def install_mjlab_compliant_hook() -> bool:
    """Give every ``mjlab.sim.Simulation`` the plant of ``myo_sim.warp``.

    ``install_plant`` adds the De Groote-Fregly muscles (models that carry their records)
    and the fast tendon and force code (every model) before mjlab captures its CUDA graphs.
    The plant is ``sim.myo_plant``. Idempotent. Without ``myo_sim.warp``
    (``myo_sim 0.2.x``) mjlab stays unchanged.
    """
    global _MJLAB_HOOK_INSTALLED
    if _MJLAB_HOOK_INSTALLED:
        return True
    try:
        from mjlab.entity import Entity  # type: ignore[import-not-found]
        from mjlab.sim import Simulation  # type: ignore[import-not-found]
        import warp as wp  # type: ignore[import-not-found]
        from myo_sim import warp as myo_warp  # type: ignore[import-not-found]
    except ImportError:
        return False
    if not hasattr(myo_warp, "install_plant"):
        raise RuntimeError("this myo_sim 0.3 preview has no install_plant; update it")

    orig_sim_init = Simulation.__init__
    orig_finish_init = Simulation._finish_init
    orig_write_data_to_sim = Entity.write_data_to_sim

    def _patched_sim_init(self: Any, *args: Any, **kwargs: Any) -> None:
        spec = kwargs.get("spec")
        if spec is not None:
            prepare_spec_for_plant(spec)
        orig_sim_init(self, *args, **kwargs)

    def _patched_finish_init(self: Any) -> None:
        model: mujoco.MjModel = self._mj_model
        if lacks_dgf_records(model):
            warnings.warn(
                "This scene's muscles run with MuJoCo's own muscle model: the body was "
                "loaded from its XML file, which has no De Groote-Fregly records. Use a "
                "model_recipe or myo_sim.load_spec to get the myo_sim 0.3 muscles.",
                stacklevel=2,
            )
        with wp.ScopedDevice(self.wp_device):
            self.myo_plant = myo_warp.install_plant(model, self._wp_model)
        orig_finish_init(self)

    def _patched_write_data_to_sim(self: Any, *args: Any, **kwargs: Any) -> None:
        env_ids = args[0] if args else kwargs.get("env_ids")
        if (
            env_ids is not None
            and self.is_actuated
            and self._data.joint_pos_target.shape[-1] != self._data.joint_pos.shape[-1]
        ):
            self._apply_actuator_controls(env_ids)
            return
        orig_write_data_to_sim(self, *args, **kwargs)

    Simulation.__init__ = _patched_sim_init  # type: ignore[method-assign]
    Simulation._finish_init = _patched_finish_init  # type: ignore[method-assign]
    Entity.write_data_to_sim = _patched_write_data_to_sim  # type: ignore[method-assign]
    _MJLAB_HOOK_INSTALLED = True
    return True
