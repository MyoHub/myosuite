# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""MyoSuite's reference PPO trainers: CPU Stable-Baselines3 and GPU mjlab (RSL-RL).

``myosuite-ppo sb3 ...`` runs :mod:`myosuite_ppo.sb3_train`, ``myosuite-ppo mjlab ...``
runs :mod:`myosuite_ppo.mjlab_train`. Submodules import their framework (SB3, or mjlab
and torch) only when used.
"""
