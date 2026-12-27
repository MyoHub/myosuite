# Copyright (c) MyoSuite Authors. All rights reserved.
# Licensed under the Apache 2 license in the root LICENSE file.
"""Measure a local wheel in a fresh uv environment. Run outside the source tree."""

import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path


def sample() -> None:
    """Time one fresh interpreter, with rendering disabled."""
    start = time.perf_counter()
    from myosuite import make_env

    imported = time.perf_counter()
    env = make_env("myoElbowPose1D6MFixed-v0")
    try:
        env.reset(seed=0)
        ready = time.perf_counter()
        action = env.action_space.sample() * 0
        for steps in (100, 2000):
            before = time.perf_counter()
            for _ in range(steps):
                _, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    env.reset()
            elapsed = time.perf_counter() - before
        print(
            json.dumps(
                {
                    "import_s": imported - start,
                    "create_reset_s": ready - imported,
                    "steps_per_s": steps / elapsed,
                }
            )
        )
    finally:
        env.close()


def main(wheel: Path) -> None:
    """Report wheel composition, installation time and five process medians."""
    with zipfile.ZipFile(wheel) as archive:
        files = archive.infolist()
        tests = [f for f in files if f.filename.startswith("myosuite/tests/")]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        python = root / (
            "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        )
        subprocess.run(["uv", "venv", "--python", sys.executable, tmp], check=True)
        install = [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            str(wheel.resolve()),
        ]
        start = time.perf_counter()
        subprocess.run(install, cwd=root, check=True)
        duration = time.perf_counter() - start
        subprocess.run(["uv", "pip", "check", "--python", str(python)], check=True)
        runs = [
            json.loads(
                subprocess.check_output(
                    [str(python), "-I", str(Path(__file__).resolve()), "--sample"],
                    cwd=root,
                    text=True,
                ).splitlines()[-1]
            )
            for _ in range(5)
        ]
        print(
            json.dumps(
                {
                    "wheel": wheel.name,
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "wheel_bytes": wheel.stat().st_size,
                    "unpacked_bytes": sum(f.file_size for f in files),
                    "test_files": len(tests),
                    "test_bytes": sum(f.file_size for f in tests),
                    "install_s": duration,
                    "median": {
                        key: statistics.median(r[key] for r in runs) for key in runs[0]
                    },
                    "runs": runs,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--sample"]:
        sample()
    elif len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        sys.exit("usage: python scripts/benchmark_install.py path/to/myosuite.whl")
