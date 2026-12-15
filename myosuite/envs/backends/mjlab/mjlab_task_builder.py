# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Factory and shared action classes for mjlab task configuration.

Exports:
- ``mjlab_env_cfg_from_task_config``: build a ManagerBasedRlEnvCfg from a TaskConfig.
- ``MyoMuscleActivationActionCfg`` / ``MyoMuscleActivationAction``: shared muscle
  action term used by all mjlab tasks. Import from here, not from registration files.
"""

from __future__ import annotations

from collections.abc import Callable
import re
from typing import TYPE_CHECKING, Any

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import terminations as mdp_terminations
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg

from myosuite.core.config import TaskConfig
from myosuite.envs.backends.mjlab.mjlab_env_base import normalize_mjlab_env_ids
from myosuite.core.terms.base_action import (
    DEFAULT_BUCHANAN_SHAPE_A,
    apply_muscle_excitation,
    validate_muscle_excitation,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch


def _anchor_exact(name: str) -> str:
    if name.startswith("^") and name.endswith("$"):
        return name
    return f"^{re.escape(name)}$"


def _matches_exact_order(
    resolved_names: tuple[str, ...] | list[str],
    requested_names: tuple[str, ...] | list[str],
) -> bool:
    if len(resolved_names) != len(requested_names):
        return False
    return all(
        resolved == req or resolved == _anchor_exact(req)
        for resolved, req in zip(resolved_names, requested_names, strict=True)
    )


class MyoMuscleActivationActionCfg(ActionTermCfg):
    """Action term config that writes directly to muscle actuator ctrl slots.

    Standalone (does not inherit BaseActionCfg) so mjlab's BaseAction._find_targets
    is never invoked — avoiding the tendon-name mismatch that occurs when the base
    class tries to resolve muscle actuator names as tendon names.

    Args:
        entity_name: mjlab scene entity key.
        actuator_names: Tuple of muscle actuator names (without ``_tendon`` suffix).
        tendon_names: Optional tuple of tendon target names in the same order as
            ``actuator_names``.  Use this for checkpoint playback so the action
            vector preserves MuJoCo actuator order even when local actuator and
            tendon indices differ.
        action_mode: How raw policy actions are mapped to muscle excitations.
            ``"buchanan"`` (default) applies Buchanan exponential twitch saturation
            on ``[0, 1]``; ``"sigmoid"`` applies the legacy ``[-1, 1]`` sigmoid.
            ``"direct"`` clamps to ``[-1, 1]`` for checkpoint playback.
            ``"excitation"`` clamps to ``[0, 1]`` when the policy already
            outputs muscle excitations directly.
        pre_physics_fn: Optional zero-argument callable ``fn(env)`` invoked at
            the end of :meth:`process_actions`, before the physics step.  Use
            this to run task-specific pre-physics logic (e.g. advancing a
            target pool) without subclassing the action term.
    """

    def __init__(
        self,
        *,
        entity_name: str,
        actuator_names: tuple[str, ...],
        tendon_names: tuple[str, ...] | None = None,
        action_mode: str = "buchanan",
        buchanan_shape_A: float = DEFAULT_BUCHANAN_SHAPE_A,
        muscle_fatigue: bool = False,
        ctrl_dt: float = 0.01,
        pre_physics_fn: Callable[..., None] | None = None,
    ) -> None:
        if action_mode not in ("buchanan", "sigmoid", "direct", "excitation"):
            raise ValueError(
                "MyoMuscleActivationActionCfg.action_mode must be "
                f"'buchanan', 'sigmoid', 'direct', or 'excitation', got {action_mode!r}."
            )
        _, validated_shape_A = validate_muscle_excitation("buchanan", buchanan_shape_A)
        super().__init__(entity_name=entity_name)
        self.actuator_names = actuator_names
        self.tendon_names = tendon_names
        self.action_mode = action_mode
        self.buchanan_shape_A = validated_shape_A
        self.muscle_fatigue = muscle_fatigue
        self.ctrl_dt = ctrl_dt
        self.pre_physics_fn = pre_physics_fn

    def build(self, env: ManagerBasedRlEnv) -> MyoMuscleActivationAction:
        return MyoMuscleActivationAction(self, env)


class MyoMuscleActivationAction(ActionTerm):
    """Map policy actions to muscle control targets.

    The default ``buchanan`` mode applies ``buchanan_excitation`` on ``[0, 1]``
    muscle commands; ``sigmoid`` uses the legacy ``ctrl = sigmoid(5 * (a - 0.5))``
    mapping; ``excitation`` clamps ``[0, 1]`` linearly; and ``direct`` clamps
    actions to ``[-1, 1]`` for checkpoint inference paths that already emit
    MuJoCo controls. All modes write directly to tendon effort targets after
    resolving the actuator-to-tendon mapping from the entity.
    """

    cfg: MyoMuscleActivationActionCfg

    def __init__(self, cfg: MyoMuscleActivationActionCfg, env: ManagerBasedRlEnv):
        import torch  # noqa: PLC0415

        super().__init__(cfg=cfg, env=env)
        mj_model = getattr(getattr(env, "sim", None), "mj_model", None)
        indexing = getattr(self._entity, "indexing", None)
        scene_act_ids: list[int] | None = None
        tendon_cols: list[int] = []
        tendon_targets: list[int] = []
        joint_cols: list[int] = []
        joint_targets: list[int] = []

        if cfg.tendon_names is not None:
            if len(cfg.tendon_names) != len(cfg.actuator_names):
                raise ValueError(
                    "MyoMuscleActivationActionCfg.tendon_names must have the "
                    "same length as actuator_names."
                )
            patterns = tuple(_anchor_exact(n) for n in cfg.tendon_names)
            target_ids, resolved_names = self._entity.find_tendons(
                patterns,
                preserve_order=True,
            )
            if len(target_ids) != len(cfg.tendon_names) or (
                all(
                    not (n.startswith("^") and n.endswith("$"))
                    for n in cfg.tendon_names
                )
                and not _matches_exact_order(resolved_names, cfg.tendon_names)
            ):
                raise ValueError(
                    "Resolved tendon order does not match requested tendon order."
                )
            tendon_cols = list(range(len(target_ids)))
            tendon_targets = list(target_ids)
            if (
                cfg.muscle_fatigue
                and indexing is not None
                and hasattr(indexing, "ctrl_ids")
            ):
                act_patterns = tuple(_anchor_exact(n) for n in cfg.actuator_names)
                act_ids, _ = self._entity.find_actuators(
                    act_patterns, preserve_order=True
                )
                if len(act_ids) == len(cfg.actuator_names):
                    scene_act_ids = indexing.ctrl_ids[act_ids].tolist()
        else:
            patterns = tuple(_anchor_exact(n) for n in cfg.actuator_names)
            actuator_ids, resolved_names = self._entity.find_actuators(
                patterns,
                preserve_order=True,
            )
            if len(actuator_ids) != len(cfg.actuator_names) or (
                all(
                    not (n.startswith("^") and n.endswith("$"))
                    for n in cfg.actuator_names
                )
                and not _matches_exact_order(resolved_names, cfg.actuator_names)
            ):
                raise ValueError(
                    f"Resolved actuator order does not match requested action order: {resolved_names} vs {cfg.actuator_names}."
                )
            if (
                mj_model is not None
                and indexing is not None
                and hasattr(indexing, "tendon_ids")
                and hasattr(indexing, "ctrl_ids")
            ):
                entity_tendons = indexing.tendon_ids.tolist()
                entity_joints = (
                    indexing.joint_ids.tolist()
                    if hasattr(indexing, "joint_ids")
                    else []
                )
                scene_act_ids = indexing.ctrl_ids[actuator_ids].tolist()
                for col, act_id in enumerate(scene_act_ids):
                    trn_type = int(mj_model.actuator_trntype[act_id])
                    trn_id = int(mj_model.actuator_trnid[act_id, 0])
                    if trn_type == mujoco.mjtTrn.mjTRN_TENDON:
                        tendon_cols.append(col)
                        tendon_targets.append(entity_tendons.index(trn_id))
                    elif trn_type == mujoco.mjtTrn.mjTRN_JOINT and entity_joints:
                        joint_cols.append(col)
                        joint_targets.append(entity_joints.index(trn_id))
                    else:
                        raise ValueError(
                            f"MyoMuscleActivationAction: actuator "
                            f"{mj_model.actuator(act_id).name!r} has unsupported trntype={trn_type}"
                        )
            else:
                tendon_cols = list(range(len(actuator_ids)))
                tendon_targets = list(actuator_ids)

        self._tendon_cols = torch.tensor(
            tendon_cols, device=self.device, dtype=torch.long
        )
        self._tendon_targets = torch.tensor(
            tendon_targets, device=self.device, dtype=torch.long
        )
        self._joint_cols = torch.tensor(
            joint_cols, device=self.device, dtype=torch.long
        )
        self._joint_targets = torch.tensor(
            joint_targets, device=self.device, dtype=torch.long
        )
        self._target_ids = self._tendon_targets
        self._num_targets = len(tendon_cols) + len(joint_cols)

        self._raw_actions = torch.zeros(
            (self.num_envs, self._num_targets), device=self.device
        )
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._fatigue: Any = None
        if cfg.muscle_fatigue:
            from myosuite.core.muscle_conditions import TorchFatigueState  # noqa: PLC0415

            if mj_model is not None:
                self._fatigue = TorchFatigueState.from_mj_model(
                    mj_model,
                    num_envs=self.num_envs,
                    device=str(self.device),
                    muscles=scene_act_ids,
                )
            else:
                self._fatigue = TorchFatigueState(
                    num_envs=self.num_envs,
                    n_muscles=self._num_targets,
                    device=str(self.device),
                )

    @property
    def action_dim(self) -> int:
        return self._num_targets

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        import torch  # noqa: PLC0415

        self._raw_actions[:] = actions.to(self.device)
        if self.cfg.action_mode == "direct":
            self._processed_actions[:] = torch.clamp(self._raw_actions, -1.0, 1.0)
        elif self.cfg.action_mode == "excitation":
            self._processed_actions[:] = torch.clamp(self._raw_actions, 0.0, 1.0)
        else:
            self._processed_actions[:] = apply_muscle_excitation(
                self._raw_actions,
                torch,
                mode=self.cfg.action_mode,
                shape_A=self.cfg.buchanan_shape_A,
            )
        if self._fatigue is not None:
            step_dt = float(getattr(self._env, "step_dt", self.cfg.ctrl_dt))
            self._processed_actions[:] = self._fatigue.step(
                self._processed_actions, step_dt
            )
        if self.cfg.pre_physics_fn is not None:
            self.cfg.pre_physics_fn(self._env)

    def apply_actions(self) -> None:
        if len(self._tendon_cols):
            self._entity.set_tendon_effort_target(
                self._processed_actions[:, self._tendon_cols],
                tendon_ids=self._tendon_targets,
            )
        if len(self._joint_cols):
            self._entity.set_joint_effort_target(
                self._processed_actions[:, self._joint_cols],
                joint_ids=self._joint_targets,
            )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            self._raw_actions.zero_()
            self._processed_actions.zero_()
            fatigue_ids = None
        else:
            fatigue_ids = normalize_mjlab_env_ids(self._env, env_ids)
            self._raw_actions[fatigue_ids] = 0.0
            self._processed_actions[fatigue_ids] = 0.0
        if self._fatigue is not None:
            self._fatigue.reset(fatigue_ids)


def mjlab_env_cfg_from_task_config(
    cfg: TaskConfig,
    spec_fn: Callable[[], Any],
    entity_name: str,
    actuators: tuple,
    observations: dict,
    actions: dict,
    rewards: dict | None = None,
    terminations: dict | None = None,
    events: dict | None = None,
    num_envs: int = 1,
    decimation: int = 10,
    sim_cfg: SimulationCfg | None = None,
    episode_length_s: float | None = None,
    init_state: Any | None = None,
) -> ManagerBasedRlEnvCfg:
    """Build a ``ManagerBasedRlEnvCfg`` from a myosuite ``TaskConfig``.

    Args:
        cfg: The myosuite task config (provides ``max_episode_steps``).
        spec_fn: Zero-argument callable returning a ``mujoco.MjSpec`` for the model.
        entity_name: Key used for the entity inside ``SceneCfg.entities``.
        actuators: Tuple of actuator cfg instances (e.g. ``XmlActuatorCfg``).
        observations: Pre-built observations dict mapping group name to ``ObservationGroupCfg``.
        actions: Pre-built actions dict.
        rewards: Optional rewards dict; omitted from cfg if None.
        terminations: Optional terminations dict; defaults to ``{"time_out": ...}`` if None.
        events: Optional events dict; omitted from cfg if None.
        num_envs: Number of parallel environments.
        decimation: Physics steps per control step.
        sim_cfg: Optional ``SimulationCfg``; defaults to the physics options
            (``<option>``) of the model built by *spec_fn*, which mjlab would
            otherwise replace with its own defaults.
        episode_length_s: Override computed episode length. If None, computed as
            ``cfg.max_episode_steps * decimation * sim_cfg.mujoco.timestep``.
        init_state: Optional ``EntityCfg.InitialStateCfg`` for the entity's reset
            pose. If None, mjlab's default (root at the origin) is used — which
            places a floating-base robot in the ground; pass an explicit standing
            pose for locomotion tasks so they match the CPU reset.

    Returns:
        A fully populated ``ManagerBasedRlEnvCfg``.
    """
    if sim_cfg is None:
        from myosuite.envs.backends.mjlab.tasks.cpu_reference import (  # noqa: PLC0415
            mujoco_cfg_from_model,
        )

        sim_cfg = SimulationCfg(mujoco=mujoco_cfg_from_model(spec_fn().compile()))

    if terminations is None:
        terminations = {
            "time_out": TerminationTermCfg(
                func=mdp_terminations.time_out, time_out=True
            ),
        }

    if episode_length_s is None:
        from myosuite.envs.backends.mjlab.tasks.cpu_reference import (  # noqa: PLC0415
            episode_length_s as _episode_length_s,
        )

        episode_length_s = _episode_length_s(
            cfg.max_episode_steps, decimation * sim_cfg.mujoco.timestep
        )

    articulation = EntityArticulationInfoCfg(actuators=actuators)
    entity_kwargs: dict[str, Any] = dict(spec_fn=spec_fn, articulation=articulation)
    if init_state is not None:
        entity_kwargs["init_state"] = init_state
    entity_cfg = EntityCfg(**entity_kwargs)
    scene_cfg = SceneCfg(num_envs=num_envs, entities={entity_name: entity_cfg})

    kwargs: dict[str, Any] = dict(
        scene=scene_cfg,
        decimation=decimation,
        episode_length_s=episode_length_s,
        observations=observations,
        actions=actions,
        terminations=terminations,
        sim=sim_cfg,
    )
    if rewards is not None:
        kwargs["rewards"] = rewards
    if events is not None:
        kwargs["events"] = events

    return ManagerBasedRlEnvCfg(**kwargs)


from myosuite.envs.backends.mjlab.bootstrap import (  # noqa: E402
    finish_deferred_mjlab_bootstrap as _finish_deferred_mjlab_bootstrap,
)

_finish_deferred_mjlab_bootstrap(__name__)
del _finish_deferred_mjlab_bootstrap
