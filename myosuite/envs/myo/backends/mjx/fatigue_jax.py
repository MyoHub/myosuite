# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Brax-style ``FatigueWrapper`` for MJX environments.

Adds the 3CC-r muscle fatigue of :class:`myosuite.physics.fatigue_jax.CumulativeFatigue`
to any ``MyoMjxEnvBase`` environment. The fatigue state is stored in
``mjx.Data.userdata``, so the wrapped step function stays JIT-compilable without
Python-side state.

Ported from ``MyoHub/myosuite`` ``mjx`` branch (commit c22af6d).
"""

from __future__ import annotations

import copy
from typing import Any

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Wrapper
from ml_collections import config_dict, ConfigDict
from mujoco import mjx

from myosuite.envs.myo.backends.mjx.brax_env import State
from myosuite.envs.myo.backends.mjx.mjx_env_base import MyoMjxEnvBase
from myosuite.physics.fatigue_jax import CumulativeFatigue
from myosuite.utils.spec_processing import compile_with_options

# Keys that may be included in the obs state from fatigue internals
ALLOWED_FATIGUE_OBS_KEYS: list[str] = ["MA", "MR", "MF"]


class FatigueWrapper(Wrapper):
    """Wrap a ``MyoMjxEnvBase`` env with cumulative muscle-fatigue dynamics.

    Fatigue state (MA, MR, MF) is stored in ``mjx.Data.userdata`` to remain
    fully JIT-compatible. ``muscle_fatigue`` only provides the parameters: its own
    MA, MR and MF keep their initial values, unlike on the CPU.

    On each ``step()``, the wrapper:

    1. Maps the action to ``ctrl`` with the wrapped env's own mapping
       (``_normalize_action``: sigmoid, clip or identity, depending on the env).
    2. Updates the fatigue model with the muscle entries of ``ctrl``.
    3. Replaces those entries with the active fraction MA.
    4. Steps the wrapped env with this ``ctrl`` via ``step_ctrl`` (no second
       mapping).
    5. Optionally adds fatigue state arrays (MA/MR/MF) to the observation.

    Args:
        env: A ``MyoMjxEnvBase`` instance to wrap.
        fatigue_config: ``ConfigDict`` with keys:
            ``fatigue_reset_vec`` (``None`` or list of per-muscle MF fractions),
            ``fatigue_reset_random`` (bool),
            ``fatigue_obs_keys`` (list of keys from ``ALLOWED_FATIGUE_OBS_KEYS``).
    """

    DEFAULT_MUSCLE_CONFIG: config_dict.ConfigDict = config_dict.create(
        fatigue_reset_vec=None,
        fatigue_reset_random=False,
        fatigue_obs_keys=[],
    )

    def __init__(
        self,
        env: MyoMjxEnvBase,
        fatigue_config: config_dict.ConfigDict = DEFAULT_MUSCLE_CONFIG,
    ) -> None:
        self.muscle_act_ind: np.ndarray = (
            env.mj_model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE
        )
        na = int(np.sum(self.muscle_act_ind))
        # Expand userdata to hold 3 × na fatigue values and recompile, keeping
        # the timestep/solver options the env set on its compiled model.
        self.nuserdata_without_fatigue: int = env.mj_model.nuserdata
        env._mj_spec.nuserdata += 3 * na
        env._mj_model = compile_with_options(env._mj_spec, env._mj_model)
        env._mjx_model = mjx.put_model(env._mj_model, impl=env.impl)

        super().__init__(env)

        self.fatigue_reset_vec = fatigue_config.fatigue_reset_vec
        self.fatigue_reset_random = fatigue_config.fatigue_reset_random
        self.fatigue_obs_keys: list[str] = list(fatigue_config.fatigue_obs_keys)
        assert all(k in ALLOWED_FATIGUE_OBS_KEYS for k in self.fatigue_obs_keys), (
            f"Invalid fatigue_obs_keys: {self.fatigue_obs_keys}. "
            f"Allowed keys are: {ALLOWED_FATIGUE_OBS_KEYS}"
        )

        self.muscle_fatigue = CumulativeFatigue(self.env.mj_model, self.n_substeps)

        _first = self.nuserdata_without_fatigue
        self.fatigue_index_MA = jp.arange(_first, _first + na)
        self.fatigue_index_MR = jp.arange(_first + na, _first + na * 2)
        self.fatigue_index_MF = jp.arange(_first + na * 2, _first + na * 3)

    def reset(self, rng: jax.Array) -> State:
        """Reset the environment and initialise fatigue state.

        Args:
            rng: JAX random key.

        Returns:
            Initial ``State`` with fatigue stored in ``data.userdata``.
        """
        rng, rng_fati = jax.random.split(rng, 2)
        state = super().reset(rng)

        fatigue = copy.copy(self.muscle_fatigue)
        fatigue.reset(
            fatigue_reset_vec=self.fatigue_reset_vec,
            fatigue_reset_random=self.fatigue_reset_random,
            key=rng_fati,
        )
        state = state.replace(data=self._store_fatigue(state.data, fatigue))
        state = state.replace(obs=self._add_fatigue_to_obs(state.obs, state.data))
        return state

    def step(self, state: State, action: jax.Array) -> State:
        """Advance one step with fatigue dynamics applied.

        Args:
            state: Current ``State`` (fatigue in ``data.userdata``).
            action: Raw policy action.

        Returns:
            Next ``State``.
        """
        # The wrapped env's own action -> ctrl mapping, applied exactly once.
        ctrl = self.env._normalize_action(action)

        fatigue = self._load_fatigue(state.data)
        fatigue.compute_act(ctrl[self.muscle_act_ind])

        # Muscles are driven by the currently active motor-unit fraction MA.
        ctrl = ctrl.at[self.muscle_act_ind].set(fatigue.MA)

        state = state.replace(data=self._store_fatigue(state.data, fatigue))
        next_state = self.env.step_ctrl(state, ctrl)
        next_state = next_state.replace(
            obs=self._add_fatigue_to_obs(next_state.obs, next_state.data)
        )
        return next_state

    def _load_fatigue(self, data: mjx.Data) -> CumulativeFatigue:
        """Return a copy of the fatigue model with the state in ``data.userdata``.

        The model stores its state on the object, so a traced function must work on a
        copy: otherwise tracers leak into ``self.muscle_fatigue``.
        """
        fatigue = copy.copy(self.muscle_fatigue)
        fatigue.MA = data.userdata[self.fatigue_index_MA]
        fatigue.MR = data.userdata[self.fatigue_index_MR]
        fatigue.MF = data.userdata[self.fatigue_index_MF]
        return fatigue

    def _store_fatigue(self, data: mjx.Data, fatigue: CumulativeFatigue) -> mjx.Data:
        """Write the state of *fatigue* into ``data.userdata``."""
        userdata = data.userdata.at[self.fatigue_index_MA].set(fatigue.MA)
        userdata = userdata.at[self.fatigue_index_MR].set(fatigue.MR)
        userdata = userdata.at[self.fatigue_index_MF].set(fatigue.MF)
        return data.replace(userdata=userdata)

    def compute_obs(self, data: mjx.Data, info: Any) -> dict[str, Any]:
        """Compute observation dict including fatigue state for *data* and *info*."""
        return self._add_fatigue_to_obs(self.env.compute_obs(data, info), data)

    def _add_fatigue_to_obs(
        self, obs: dict[str, Any], data: mjx.Data
    ) -> dict[str, Any]:
        """Append requested fatigue arrays to the ``"fatigue_state"`` observation.

        Args:
            obs: Current obs dict.
            data: Current ``mjx.Data`` with fatigue in ``userdata``.

        Returns:
            Updated obs dict.
        """
        if not self.fatigue_obs_keys:
            return obs
        obs_state = jp.array([])
        if "MA" in self.fatigue_obs_keys:
            obs_state = data.userdata[self.fatigue_index_MA]
        if "MR" in self.fatigue_obs_keys:
            obs_state = jp.concatenate(
                [obs_state, data.userdata[self.fatigue_index_MR]], axis=-1
            )
        if "MF" in self.fatigue_obs_keys:
            obs_state = jp.concatenate(
                [obs_state, data.userdata[self.fatigue_index_MF]], axis=-1
            )
        return {**obs, "fatigue_state": obs_state}

    def set_fatigue_reset_random(self, fatigue_reset_random: bool) -> None:
        """Toggle random fatigue initialisation.

        Args:
            fatigue_reset_random: If True, use random initial fatigue state.
        """
        self.fatigue_reset_random = fatigue_reset_random

    @classmethod
    def skim_config(
        cls,
        config: ConfigDict,
        config_overrides: dict[str, Any] | None = None,
    ) -> tuple[ConfigDict, ConfigDict]:
        """Extract fatigue-specific keys from *config* and *config_overrides*.

        Separates ``fatigue_config`` sub-dict from the main env config so that
        the base env constructor doesn't receive unknown keys.

        Args:
            config: Full environment config that may contain a ``fatigue_config``
                sub-dict.
            config_overrides: Optional override dict; fatigue keys are extracted
                and applied to *fatigue_config*.

        Returns:
            Tuple ``(config, fatigue_config)`` where *config* no longer contains
            ``fatigue_config`` and *fatigue_config* holds the merged values.
        """
        if config_overrides is None:
            config_overrides = {}
        # Deep-copy the class default to avoid mutating it across calls.
        fatigue_config = copy.deepcopy(FatigueWrapper.DEFAULT_MUSCLE_CONFIG)
        if "fatigue_config" in config:
            fatigue_config = config.fatigue_config
            del config.fatigue_config
        for k in list(fatigue_config.keys()):
            if k in config_overrides:
                fatigue_config[k] = config_overrides.pop(k)
        config.update(config_overrides)
        return config, fatigue_config
