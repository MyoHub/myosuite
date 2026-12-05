# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Canonical TD3 trainer (FastTD3 variant, Seo et al., 2025) for MyoSuite."""

from myosuite_td3.networks import Actor, Critic, DistributionalQNetwork
from myosuite_td3.reward import RewardNormalizer
from myosuite_td3.train import TD3Config, evaluate_actor, train_td3

__all__ = [
    "Actor",
    "Critic",
    "DistributionalQNetwork",
    "RewardNormalizer",
    "TD3Config",
    "evaluate_actor",
    "train_td3",
]
