# Copyright (c) MyoSuite Authors. All rights reserved.
# Licensed under the Apache 2 license in the LICENSE file.
"""Exercise the package smoke script without invoking Conda or pip."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier1

_SCRIPT = Path(__file__).resolve().parents[2] / ".github/test_deploy.sh"
_RECORD = r"""
export TMPDIR="$PWD/smoke space"
trap 'echo caller-exit' EXIT
calls=0
fail=$1
conda() {
    printf '%s\t%s\t%s\t%s\t%s\n' "$PWD" "$1" "$2" "$3" "${*:4}"
    calls=$((calls + 1))
    if [[ "$calls" == "$fail" ]]; then return 23; fi
}
pip() { echo "unexpected direct pip"; }
python3() { echo "unexpected direct python3"; }
python() { echo "unexpected direct python"; }
"""


@pytest.mark.parametrize("fail", [0, 1, 2, 3, 4])
def test_deploy_uses_a_disposable_prefix(tmp_path: Path, fail: int) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("package smoke checks require Bash")
    scratch = tmp_path / "smoke space"
    scratch.mkdir()
    source = _SCRIPT.read_text(encoding="utf-8")
    script = tmp_path / ".github" / "smoke.sh"
    script.parent.mkdir()
    tests = tmp_path / "myosuite" / "tests"
    tests.mkdir(parents=True)
    for name in ("__init__.py", "test_envs.py", "test_myo.py"):
        shutil.copyfile(Path(__file__).parent / name, tests / name)
    script.write_text(_RECORD + source, encoding="utf-8", newline="\n")
    result = subprocess.run(
        [bash, "--noprofile", "--norc", str(script), str(fail)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == (23 if fail else 0), result
    output = result.stdout.splitlines()
    assert output.pop() == "caller-exit"
    rows = [line.split("\t") for line in output]
    assert len(rows) == (fail or 4)
    workdir = rows[0][0]
    assert "/smoke space/" in workdir
    expected = [
        ("create", "python=3.11 -y"),
        ("run", "python -I -m pip install -U myosuite scipy pytest"),
        ("run", "python -I -c import myosuite"),
        (
            "run",
            "python -I -m pytest -o addopts= -p no:cacheprovider smoke_tests/test_myo.py",
        ),
    ]
    for row, (command, args) in zip(rows, expected):
        assert row == [workdir, command, "--prefix", f"{workdir}/env", args]
    assert not list(scratch.iterdir())
