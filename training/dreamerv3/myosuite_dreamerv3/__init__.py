# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""DreamerV3 world-model integration for MyoSuite CPU, MJX, and mjlab environments."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from myosuite_dreamerv3.export import (
    DreamerV3TorchPolicy,
    evaluate_dreamer_torch_policy,
    evaluate_exported_onnx_stateful,
    export_dreamerv3_onnx,
    export_dreamerv3_torchscript,
    load_dreamerv3_torch_policy,
    write_onnx_deployment_manifest,
)
from myosuite_dreamerv3.hf import (
    resolve_dreamerv3_checkpoint,
    stage_hf_release_bundle,
    upload_hf_release_bundle,
)

if TYPE_CHECKING:
    from myosuite_dreamerv3.env import DreamerEnv, wrap_dreamer_env
    from myosuite_dreamerv3.mjlab_driver import MjlabDriver
    from myosuite_dreamerv3.mjx_driver import MJXDriver


def __getattr__(name: str) -> Any:
    if name in ("DreamerEnv", "wrap_dreamer_env"):
        from myosuite_dreamerv3 import env as _env

        return getattr(_env, name)
    if name == "MjlabDriver":
        from myosuite_dreamerv3.mjlab_driver import MjlabDriver as _MjlabDriver

        return _MjlabDriver
    if name == "MJXDriver":
        from myosuite_dreamerv3.mjx_driver import MJXDriver as _MJXDriver

        return _MJXDriver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DreamerEnv",
    "DreamerV3TorchPolicy",
    "MJXDriver",
    "MjlabDriver",
    "evaluate_dreamer_torch_policy",
    "evaluate_exported_onnx_stateful",
    "export_dreamerv3_onnx",
    "export_dreamerv3_torchscript",
    "load_dreamerv3_torch_policy",
    "resolve_dreamerv3_checkpoint",
    "stage_hf_release_bundle",
    "upload_hf_release_bundle",
    "wrap_dreamer_env",
    "write_onnx_deployment_manifest",
]
