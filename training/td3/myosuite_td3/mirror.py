# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Left-right mirror map of an environment, for a mirror-symmetric actor and mirrored replay."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SIDES = (("_r", "_l"), ("_R", "_L"), ("_right", "_left"))


@dataclass(frozen=True)
class MirrorMap:
    """The reflection of an environment's observations and actions across its sagittal plane.

    The mirrored observation is ``obs[..., obs_index] * obs_sign`` and the mirrored action
    ``act[..., act_index]``. Both reflections are involutions, so applying one twice
    returns the input. The task or body that defines the observation layout provides the
    map; the trainer does not derive it.

    Attributes:
        obs_index: Source index of every mirrored observation entry, shape ``(n_obs,)``.
        obs_sign: Sign of every mirrored observation entry (+1 or -1), shape ``(n_obs,)``.
        act_index: Source index of every mirrored action entry, shape ``(n_act,)``.
    """

    obs_index: np.ndarray
    obs_sign: np.ndarray
    act_index: np.ndarray

    def __post_init__(self) -> None:
        oi, os_, ai = (
            np.asarray(a) for a in (self.obs_index, self.obs_sign, self.act_index)
        )
        if oi.ndim != 1 or os_.shape != oi.shape or ai.ndim != 1:
            raise ValueError("MirrorMap expects 1-D obs_index, obs_sign and act_index")
        for name, idx in (("obs_index", oi), ("act_index", ai)):
            if not np.array_equal(np.sort(idx), np.arange(idx.size)):
                raise ValueError(f"{name} is not a permutation")
            if not np.array_equal(idx[idx], np.arange(idx.size)):
                raise ValueError(f"{name} is not an involution")
        if not np.all(np.abs(os_) == 1) or not np.array_equal(
            os_ * os_[oi], np.ones_like(os_)
        ):
            raise ValueError(
                "obs_sign must be +-1 and equal for the two entries of a pair"
            )
        object.__setattr__(self, "obs_index", oi.astype(np.int64))
        object.__setattr__(self, "obs_sign", os_.astype(np.float32))
        object.__setattr__(self, "act_index", ai.astype(np.int64))

    @property
    def n_obs(self) -> int:
        """Observation dimension."""
        return int(self.obs_index.size)

    @property
    def n_act(self) -> int:
        """Action dimension."""
        return int(self.act_index.size)

    @classmethod
    def load(cls, path: str | Path) -> MirrorMap:
        """Read a map from an ``.npz`` with ``obs_index``, ``obs_sign`` and ``act_index``."""
        with np.load(path) as data:
            return cls(data["obs_index"], data["obs_sign"], data["act_index"])

    def save(self, path: str | Path) -> None:
        """Write the map as ``.npz``."""
        np.savez(
            path,
            obs_index=self.obs_index,
            obs_sign=self.obs_sign,
            act_index=self.act_index,
        )

    def tensors(
        self, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(obs_index, obs_sign, act_index)`` on ``device``."""
        return (
            torch.as_tensor(self.obs_index, dtype=torch.long, device=device),
            torch.as_tensor(self.obs_sign, dtype=torch.float32, device=device),
            torch.as_tensor(self.act_index, dtype=torch.long, device=device),
        )


def mirror_names(names: Sequence[str]) -> np.ndarray:
    """Left-right partner index of every name (``_r``/``_l``, ``_R``/``_L``, ``_right``/``_left``).

    A name without a side suffix is its own partner.

    Args:
        names: Names of the actuators (or any ordered entities) in action order.

    Returns:
        ``(len(names),)`` index array; ``result[i]`` is the position of the partner of ``i``.

    Raises:
        ValueError: If a sided name has no partner.
    """
    pos = {n: i for i, n in enumerate(names)}
    out = np.arange(len(names))
    for i, name in enumerate(names):
        for a, b in _SIDES:
            for x, y in ((a, b), (b, a)):
                if name.endswith(x):
                    partner = name[: -len(x)] + y
                    if partner not in pos:
                        raise ValueError(
                            f"{name!r} has no left-right partner {partner!r}"
                        )
                    out[i] = pos[partner]
    return out


@torch.no_grad()
def mirror_batch(
    batch: dict[str, Any], mirror: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> dict[str, Any]:
    """Concatenate a replay batch with its mirror image (twice the transitions).

    Rewards, terminations and horizons are mirror invariant, so only observations and
    actions are reflected.

    Args:
        batch: Output of ``SimpleReplayBuffer.sample``.
        mirror: ``MirrorMap.tensors`` of the training device.

    Returns:
        A batch of twice the size.
    """
    oi, osg, ai = mirror
    nxt = batch["next"]
    out_next = {k: torch.cat([v, v]) for k, v in nxt.items() if k != "observations"}
    out_next["observations"] = torch.cat(
        [nxt["observations"], nxt["observations"][:, oi] * osg]
    )
    return {
        "observations": torch.cat(
            [batch["observations"], batch["observations"][:, oi] * osg]
        ),
        "actions": torch.cat([batch["actions"], batch["actions"][:, ai]]),
        "next": out_next,
    }
