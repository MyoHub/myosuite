# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Runtime policy loading: checkpoints, ONNX export and inference, manifests, action maps.

Environments, integrations and visualization load policies, so this code sits in
``core/``, below them. ``rslrl_policy`` imports torch when it is imported, and
``export_onnx`` does if torch is installed; the other submodules import torch,
onnxruntime, mjlab or stable-baselines3 only when a function needs them. Import the submodule you need, e.g.
``from myosuite.core.policies.checkpoint_utils import load_policy``.
"""
