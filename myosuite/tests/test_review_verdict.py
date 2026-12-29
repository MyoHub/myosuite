"""The local review records a verdict only from one well-formed final line."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "review" / "verdict.sh"

CASES = {
    "pass": ("Findings: none.\nVERDICT: pass\n\n", "pass"),
    "fail": ("1. defect at a.py:3\nVERDICT: fail\n", "fail"),
    "unverified": ("No access.\nVERDICT: unverified\n", "unverified"),
    "padded": ("ok\n  VERDICT: pass  \n", "pass"),
    "malformed": ("VERDICT: passed\n", "unverified"),
    "trailing text": ("VERDICT: pass\nThe fix looks right.\n", "unverified"),
    "contradictory": ("VERDICT: fail\nVERDICT: pass\n", "unverified"),
    "same verdict twice": ("VERDICT: pass\nVERDICT: pass\n", "unverified"),
    "missing": ("Findings: none.\n", "unverified"),
    "empty": ("", "unverified"),
    "fail, CRLF blank line": ("VERDICT: fail\r\n \t\r\n", "fail"),
    "pass, CRLF blank line": ("VERDICT: pass\r\n\r\n", "pass"),
}


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("name", list(CASES))
def test_parse_verdict(name: str, tmp_path: Path) -> None:
    text, expected = CASES[name]
    out = tmp_path / "review.txt"
    out.write_bytes(text.encode())  # exact bytes, CRLF included
    result = subprocess.run(
        ["bash", "-c", 'source "$0"; parse_verdict "$1"', str(SCRIPT), str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == expected
