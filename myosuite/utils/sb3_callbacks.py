# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Stable-Baselines3 training callbacks.

``OnnxCheckpointCallback`` is used through ``myosuite_ppo.sb3_callbacks`` (``training/ppo``),
which re-exports this class without a warning. Its single definition stays here until
MyoSuite 4.0 (``myosuite`` must not import ``training/``); its name here warns with a
``DeprecationWarning``.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback

from myosuite.core.policies.export_onnx import export_sb3_to_onnx
from myosuite.core.policies.onnx_checkpoint import (
    _FATIGUE_STATE_KEY,
    _VEC_NORMALIZE_KEY,
    bundle_onnx_with_checkpoint,
    get_env_fatigue_state,
    get_vec_normalize_state,
)


class OnnxCheckpointCallback(BaseCallback):
    """Save SB3 checkpoints as ONNX bundles at a fixed timestep interval.

    When the model trains behind a ``VecNormalize``, its observation normalization
    is folded into the ONNX graph (which then takes raw observations) and its
    statistics are stored in the bundle metadata under ``"vec_normalize"``; restore
    them for resuming with :func:`~myosuite.core.policies.onnx_checkpoint.vec_normalize_from_state`.

    Args:
        checkpoint_dir: Directory to write ``.onnx`` bundle files into.
        task_id: Environment ID stored in the bundle metadata.
        obs_dim: Observation vector dimension.
        act_dim: Action vector dimension.
        save_freq: Interval in total environment timesteps between saves.
    """

    def __init__(
        self,
        *,
        checkpoint_dir: Path,
        task_id: str,
        obs_dim: int,
        act_dim: int,
        save_freq: int,
        env: Any | None = None,
    ) -> None:
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.task_id = task_id
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.save_freq = max(1, save_freq)
        self._fatigue_env = env
        self._last_save_timestep = 0

    def _save_bundle(self, stem: str) -> None:
        assert self.model is not None
        with tempfile.TemporaryDirectory(prefix="cpu-onnx-") as tmp_dir:
            tmp_root = Path(tmp_dir)
            native_ckpt = tmp_root / f"{stem}.zip"
            onnx_path = tmp_root / f"{stem}.onnx"
            self.model.save(native_ckpt)
            vec_normalize = self.model.get_vec_normalize_env()
            export_sb3_to_onnx(
                checkpoint=native_ckpt,
                output=onnx_path,
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                vec_normalize=vec_normalize,
            )
            metadata: dict[str, Any] = {
                "task_id": self.task_id,
                "obs_dim": self.obs_dim,
                "act_dim": self.act_dim,
                "num_timesteps": int(self.model.num_timesteps),
            }
            if vec_normalize is not None:
                metadata[_VEC_NORMALIZE_KEY] = get_vec_normalize_state(vec_normalize)
            env = self._fatigue_env or getattr(self.model, "env", None)
            fatigue_state = get_env_fatigue_state(env) if env is not None else None
            if fatigue_state is not None:
                metadata[_FATIGUE_STATE_KEY] = fatigue_state
            bundle_onnx_with_checkpoint(
                onnx_path=onnx_path,
                checkpoint_path=native_ckpt,
                framework=f"sb3-{type(self.model).__name__.lower()}",
                metadata=metadata,
                output_path=self.checkpoint_dir / f"{stem}.onnx",
            )

    def _on_step(self) -> bool:
        # Compare against num_timesteps (not n_calls) so save_freq is in terms
        # of total environment timesteps regardless of n_envs.
        if self.model.num_timesteps - self._last_save_timestep >= self.save_freq:
            self._save_bundle(f"model_{self.model.num_timesteps}")
            self._last_save_timestep = self.model.num_timesteps
        return True

    def _on_training_end(self) -> None:
        self._save_bundle("model_final")


# Deprecated name: reachable through ``__getattr__`` only, so every use warns.
_MOVED_TO_MYOSUITE_PPO = {
    "OnnxCheckpointCallback": globals().pop("OnnxCheckpointCallback")
}

__all__ = ["OnnxCheckpointCallback"]


def __dir__() -> list[str]:
    return sorted({*globals(), *_MOVED_TO_MYOSUITE_PPO})


def __getattr__(name: str) -> Any:
    if name in _MOVED_TO_MYOSUITE_PPO:
        warnings.warn(
            f"myosuite.utils.sb3_callbacks.{name} is deprecated and will be removed in "
            f"MyoSuite 4.0; use myosuite_ppo.sb3_callbacks.{name} from training/ppo "
            "(pip install --no-deps -e training/ppo, after MyoSuite from the same checkout).",
            DeprecationWarning,
            stacklevel=2,
        )
        return _MOVED_TO_MYOSUITE_PPO[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
