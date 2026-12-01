# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myosuite-ppo`` CLI and the deprecated ``scripts/train_*.py`` forwarders.

``myosuite/tests/test_sb3_helpers_deprecation.py`` checks that ``myosuite_ppo`` re-exports the
SB3 helpers defined in ``myosuite.utils`` without a warning.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from myosuite_ppo.cli import main as cli_main

_REPO = Path(__file__).resolve().parents[3]


@pytest.mark.tier1
def test_cli_help_and_unknown_backend(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "sb3" in out and "mjlab" in out
    assert cli_main(["not-a-backend"]) == 2


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(_REPO), env.get("PYTHONPATH", "")) if p
    )
    return subprocess.run(
        [sys.executable, *args],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.tier2
def test_sb3_script_forwards_with_a_deprecation_warning() -> None:
    pytest.importorskip("stable_baselines3")
    proc = _run("scripts/train_sb3.py", "--help")
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "--timesteps" in proc.stdout
    assert "DeprecationWarning" in proc.stderr and "myosuite-ppo sb3" in proc.stderr


@pytest.mark.tier2
def test_mjlab_script_forwards_with_a_deprecation_warning() -> None:
    pytest.importorskip("mjlab")
    proc = _run("scripts/train_mjlab.py", "myoElbowPose1D6MRandom-v0", "--help")
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "DeprecationWarning" in proc.stderr and "myosuite-ppo mjlab" in proc.stderr


@pytest.mark.tier2
def test_cli_sb3_trains_and_saves(tmp_path: Path) -> None:
    pytest.importorskip("stable_baselines3")
    out = tmp_path / "model"
    args = ["sb3", "myoFingerReachFixed-v0", "--timesteps", "64"]
    assert cli_main([*args, "--eval-episodes", "1", "--out", str(out)]) == 0
    assert out.with_suffix(".zip").is_file()


@pytest.mark.tier2
def test_mjlab_defaults_are_the_registered_runner_config() -> None:
    pytest.importorskip("mjlab")
    from mjlab.tasks.registry import load_rl_cfg

    import myosuite.envs.myo.backends.mjlab  # noqa: F401  (registers the twins)
    from myosuite_ppo.mjlab_train import TrainConfig

    env_id = "myoElbowPose1D6MRandom-v0"
    assert TrainConfig.from_task(env_id).agent == load_rl_cfg(env_id)
