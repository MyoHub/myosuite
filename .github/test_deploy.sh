#!/usr/bin/env bash
(
    set -euo pipefail
    tests="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../myosuite/tests" && pwd)"
    CDPATH= cd -- "${TMPDIR:-/tmp}"
    smoke_dir=$(mktemp -d "$PWD/myosuite.XXXXXXXX")
    readonly smoke_dir
    trap 'cd / && rm -rf -- "$smoke_dir"' EXIT
    cd -- "$smoke_dir"
    export TMPDIR="$smoke_dir"
    mkdir smoke_tests
    cp "$tests"/{__init__,test_envs,test_myo}.py smoke_tests/
    prefix="$PWD/env"
    conda create --prefix "$prefix" python=3.11 -y
    conda run --prefix "$prefix" python -I -m pip install -U myosuite scipy pytest
    conda run --prefix "$prefix" python -I -c "import myosuite"
    conda run --prefix "$prefix" python -I -m pytest -o addopts= -p no:cacheprovider smoke_tests/test_myo.py
)
