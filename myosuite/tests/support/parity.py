# Copyright (c) MyoSuite Authors. All rights reserved.
# Licensed under the Apache 2 license in the LICENSE file.
"""Frozen CPU rollout locations shared by generation and replay."""

from pathlib import Path

import mujoco

BASELINE_DIR = Path(__file__).resolve().parents[1] / "parity_baselines"

# MuJoCo 3.16 corrected tendon wrapping and height field margins. Version
# 3.17 changed positive margin contacts. See parity_baselines/README.md.
VERSIONED_ENVS = (
    "myoChallengeBaodingP2-v1",
    "myoChallengeRelocateP1-v0",
    "myoHandReorient8-v0",
    "myoLegRoughTerrainWalk-v0",
)
ENGINE_VERSIONS = ("3.16.0", "3.17.0")


def baseline_path(env_id: str) -> Path:
    """Return the expected file even if a required recording is missing."""
    major, minor, *_ = mujoco.mj_versionString().split(".")
    version = f"{major}.{minor}.0"
    directory = BASELINE_DIR
    if env_id in VERSIONED_ENVS and version in ENGINE_VERSIONS:
        directory = directory / f"mujoco-{version}"
    return directory / f"{env_id}.pkl"
