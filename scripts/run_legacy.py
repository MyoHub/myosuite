#!/usr/bin/env python3
"""Run Python with the checkout and myo-sim 0.2.5 in an isolated uv environment."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Select the legacy provider and forward Python's exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjlab", action="store_true", help="Include mjlab for CUDA.")
    parser.add_argument("--check", action="store_true", help="Check 90 upper limb IDs.")
    parser.add_argument(
        "args", nargs=argparse.REMAINDER, help="Python arguments after --"
    )
    opts = parser.parse_args(argv)
    args = opts.args[1:] if opts.args[:1] == ["--"] else opts.args
    if opts.check == bool(args):
        parser.error("Choose --check or pass a Python command after --.")

    script = Path(__file__).resolve()
    package = "myosuite[mjlab]" if opts.mjlab else "myosuite"
    requirements = [
        f"{package} @ {script.parents[1].as_uri()}",
        "myo-sim==0.2.5",
        "mujoco==3.11.0",
    ]
    if opts.mjlab:
        requirements.extend(
            [
                "mjlab==1.6.1",
                "mujoco-warp==3.11.0",
                "torch==2.14.0",
                "warp-lang==1.20.1",
            ]
        )
    if opts.check:
        args = [str(script.with_name("check_upper_limb.py"))]
        if opts.mjlab:
            args.append("--cuda")

    command = ["uv", "run", "--no-project", "--isolated", "--python", "3.12"]
    for requirement in requirements:
        command.extend(["--with", requirement])
    return subprocess.run(
        [*command, "--", "python", "-I", *args], check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
