# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjlab simulation hook routing DGF/compliant models through ``myo_sim.warp.put_model``."""

from __future__ import annotations

from typing import Any

from myosuite.physics.compliant_plant import has_dgf_actuators, prepare_spec_for_plant

_MJLAB_HOOK_INSTALLED = False


def install_mjlab_compliant_hook() -> bool:
    """Route ``mjlab.sim.Simulation`` model creation through ``myo_sim.warp.put_model`` when needed.

    Idempotent: safe to call multiple times. ``v0`` models (``has_dgf_actuators == False``)
    use ``mjlab``'s stock ``mujoco_warp.put_model`` path unchanged.
    """
    global _MJLAB_HOOK_INSTALLED
    if _MJLAB_HOOK_INSTALLED:
        return True
    try:
        from mjlab.entity import Entity  # type: ignore[import-not-found]
        from mjlab.sim import Simulation  # type: ignore[import-not-found]
        import mujoco as _mj
        import warp as wp  # type: ignore[import-not-found]
        from myo_sim.warp import put_model as myo_warp_put_model  # type: ignore[import-not-found]
    except ImportError:
        return False

    orig_sim_init = Simulation.__init__
    orig_init_with_model = Simulation._init_with_model
    orig_write_data_to_sim = Entity.write_data_to_sim

    def _patched_sim_init(self: Any, *args: Any, **kwargs: Any) -> None:
        spec = kwargs.get("spec")
        if spec is not None:
            prepare_spec_for_plant(spec)
        orig_sim_init(self, *args, **kwargs)

    def _patched_init_with_model(self: Any, model: _mj.MjModel) -> None:
        if not has_dgf_actuators(model):
            orig_init_with_model(self, model)
            return
        self._mj_model = model
        self._mj_data = _mj.MjData(model)
        _mj.mj_forward(self._mj_model, self._mj_data)
        with wp.ScopedDevice(self.wp_device):
            wp_model, _ = myo_warp_put_model(self._mj_model)
            self._wp_model = wp_model
            self.cfg.apply_wp_opt(self._wp_model.opt)
            self._finish_init()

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
    Simulation._init_with_model = _patched_init_with_model  # type: ignore[method-assign]
    Entity.write_data_to_sim = _patched_write_data_to_sim  # type: ignore[method-assign]
    _MJLAB_HOOK_INSTALLED = True
    return True
