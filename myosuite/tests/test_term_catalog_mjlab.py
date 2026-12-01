# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``catalog(include_mjlab=True)`` lists the shared mjlab MDP terms.

Kept apart from ``test_term_catalog.py`` so only this module joins the mjlab CI job.
"""

from __future__ import annotations

import pkgutil

import pytest

pytestmark = pytest.mark.tier1

pytest.importorskip("mjlab")


def test_catalog_includes_every_mjlab_mdp_module() -> None:
    import myosuite.envs.myo.backends.mjlab.tasks.mdp as mdp
    from myosuite.terms.catalog import catalog

    expected = {
        module.name
        for module in pkgutil.iter_modules(mdp.__path__, mdp.__name__ + ".")
        if not module.ispkg and not module.name.rsplit(".", 1)[-1].startswith("_")
    }
    assert expected, f"no modules found in {mdp.__name__}"

    entries = catalog(kind="mjlab", include_mjlab=True)
    assert all(entry.kind == "mjlab" for entry in entries)
    found = {entry.module for entry in entries}
    assert (
        expected <= found
    ), f"mjlab MDP modules missing from the catalog: {sorted(expected - found)}"
