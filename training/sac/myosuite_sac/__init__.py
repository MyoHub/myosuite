# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Canonical off-policy Soft Actor-Critic (SAC) trainer for MyoSuite.

The vector env, replay buffer, evaluation and ONNX export come from
``myosuite_training`` (``training/common``).
"""

from myosuite_sac.networks import GaussianDistCritic, SACActor, ZetaNoiseSampler
from myosuite_sac.train import SACConfig, train_sac

__all__ = [
    "GaussianDistCritic",
    "SACActor",
    "SACConfig",
    "ZetaNoiseSampler",
    "train_sac",
]
