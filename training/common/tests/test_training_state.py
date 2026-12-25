# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Gradient clipping and training-state round trip."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from myosuite_training.training_state import (  # noqa: E402
    load_training_state,
    optimizer_step,
    resume_settings,
    save_training_state,
)


@pytest.mark.tier1
def test_optimizer_step_clips_the_gradient_norm() -> None:
    p = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.SGD([p], lr=1.0)
    optimizer_step(opt, (p * 100.0).sum(), max_grad_norm=5.0)
    assert torch.linalg.vector_norm(p).item() == pytest.approx(5.0, rel=1e-4)
    with torch.no_grad():
        p.zero_()
    optimizer_step(opt, (p * 100.0).sum())
    assert torch.linalg.vector_norm(p).item() == pytest.approx(200.0)


@pytest.mark.tier1
def test_training_state_restores_weights_optimizer_and_random_state(
    tmp_path: Path,
) -> None:
    def build() -> tuple[torch.nn.Linear, torch.optim.Adam, torch.Tensor]:
        net = torch.nn.Linear(3, 2)
        return net, torch.optim.Adam(net.parameters(), lr=1e-2), torch.zeros(1)

    def train(net: torch.nn.Module, opt: torch.optim.Optimizer) -> None:
        optimizer_step(opt, net(torch.randn(8, 3)).square().mean())

    torch.manual_seed(0)
    net, opt, extra = build()
    train(net, opt)
    extra.fill_(3.0)
    run = {"method": "test"}
    save_training_state(
        tmp_path / "training_state.pt",
        run=run,
        components={"net": net, "opt": opt, "extra": extra},
        counters={"global_step": 1},
    )
    train(net, opt)
    expected = net.weight.detach().clone()

    torch.manual_seed(1)
    net2, opt2, extra2 = build()
    components = {"net": net2, "opt": opt2, "extra": extra2}
    counters = load_training_state(tmp_path, run=run, components=components)
    assert counters == {"global_step": 1}
    assert extra2.item() == 3.0
    train(net2, opt2)
    assert torch.equal(net2.weight, expected)
    with pytest.raises(ValueError, match="other settings.*method"):
        load_training_state(tmp_path, run={"method": "other"}, components=components)


@pytest.mark.tier1
def test_resume_settings_cover_learning_but_not_budget_fields(tmp_path: Path) -> None:
    @dataclass
    class Config:
        gamma: float = 0.99
        max_global_steps: int = 10
        mirror_map: Path | None = None

    base = resume_settings("test", Config())
    assert base == resume_settings("test", Config(max_global_steps=20))
    assert base != resume_settings("test", Config(gamma=0.9))
    cfg = Config(mirror_map=tmp_path / "map")
    cfg.mirror_map.write_bytes(b"a")
    before = resume_settings("test", cfg)
    moved = replace(cfg, mirror_map=tmp_path / "copy")
    moved.mirror_map.write_bytes(b"a")
    assert resume_settings("test", moved) == before
    moved.mirror_map.write_bytes(b"b")
    assert resume_settings("test", moved) != before


@pytest.mark.tier1
def test_stale_outputs_are_removed_except_in_the_resumed_folder(tmp_path: Path) -> None:
    from myosuite_training.training_state import (
        RUN_OUTPUTS,
        remove_stale_outputs,
        resume_run_dir,
    )

    run, other = tmp_path / "run", tmp_path / "other"
    for folder in (run, other):
        folder.mkdir()
        for name in RUN_OUTPUTS:
            (folder / name).write_text("old")
    assert resume_run_dir(run) == resume_run_dir(run / "training_state.pt") == run
    remove_stale_outputs(run, run)
    remove_stale_outputs(run, run / "training_state.pt")
    assert all((run / name).exists() for name in RUN_OUTPUTS)
    remove_stale_outputs(run, other)
    assert not any((run / name).exists() for name in RUN_OUTPUTS)
    assert all((other / name).exists() for name in RUN_OUTPUTS)
    remove_stale_outputs(other, None)
    assert not list(other.iterdir())
