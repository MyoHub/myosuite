# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for the isolated upper limb launcher."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest

from scripts import check_upper_limb, run_legacy

pytestmark = pytest.mark.tier1


def test_forward_python_arguments_and_status() -> None:
    args = ["-c", "import sys; sys.exit(17)", "two words", "a&b"]
    with patch("scripts.run_legacy.subprocess.run") as child:
        child.return_value.returncode = 17
        assert run_legacy.main(["--", *args]) == 17
    command = child.call_args.args[0]
    assert {"--isolated", "--no-project", "myo-sim==0.2.5"} <= set(command)
    assert not any("mjlab" in arg for arg in command)
    assert command[command.index("--") + 1 :] == ["python", "-I", *args]


def test_mjlab_check_requests_cuda() -> None:
    with patch("scripts.run_legacy.subprocess.run") as child:
        run_legacy.main(["--mjlab", "--check"])
    command = child.call_args.args[0]
    assert any(arg.startswith("myosuite[mjlab] @ ") for arg in command)
    assert command[-2].endswith("check_upper_limb.py")
    assert command[-1] == "--cuda"


@pytest.mark.parametrize("args", [[], ["--check", "--", "run.py"]])
def test_requires_one_operation(args: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        run_legacy.main(args)
    assert exc.value.code == 2


def test_check_rejects_another_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["check_upper_limb.py"])
    monkeypatch.setattr(check_upper_limb.myo_sim, "__version__", "0.0.0")
    with pytest.raises(SystemExit) as exc:
        check_upper_limb.main()
    assert exc.value.code == 2


def test_check_rejects_missing_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["check_upper_limb.py"])
    monkeypatch.setattr(check_upper_limb.myo_sim, "__version__", "0.2.5")
    monkeypatch.setattr(check_upper_limb, "myosuite_env_suite", [])
    with pytest.raises(ValueError, match="Expected 90"):
        check_upper_limb.main()
