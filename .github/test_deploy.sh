#!/usr/bin/env bash
(
    set -euo pipefail
    CDPATH= cd -- "${TMPDIR:-/tmp}"
    smoke_dir=$(mktemp -d "$PWD/myosuite.XXXXXXXX")
    readonly smoke_dir
    trap 'cd / && rm -rf -- "$smoke_dir"' EXIT
    cd -- "$smoke_dir"
    export TMPDIR="$smoke_dir"
    prefix="$PWD/env"
    conda create --prefix "$prefix" python=3.11 -y
    conda run --prefix "$prefix" python -I -m pip install -U myosuite scipy pytest
    conda run --prefix "$prefix" python -I -c "import myosuite"
    conda run --prefix "$prefix" python -I -m pytest -o addopts= -p no:cacheprovider --pyargs myosuite.tests.test_myo
)
