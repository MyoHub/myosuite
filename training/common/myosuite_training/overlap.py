# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Run a vector step's updates while the environments step (``--overlap`` of off-policy trainers)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

import torch


def use_overlap(overlap: bool, learning_starts: int, device: torch.device) -> bool:
    """Whether the updates run while the environments step (``overlap``, CUDA only).

    Raises:
        ValueError: If overlap would run with ``learning_starts < 1``.
    """
    if not overlap or device.type != "cuda":
        return False
    if learning_starts < 1:
        raise ValueError("overlap needs learning_starts >= 1 (or --no-overlap)")
    return True


class OverlappedUpdates:
    """Runs updates in a second thread, on a second CUDA stream, while the caller steps the envs.

    Per vector step: :meth:`start` the updates, step the environments, then :meth:`wait`
    before the step's transition is stored or the normalizer statistics change. The updates
    must not read what the step writes, so they sample the buffer and read the normalizer
    statistics as they were before the step, and a new transition is first used one step
    later. They draw their random numbers from :attr:`generator` (seeded), the step from the
    global random state, so seeded runs with and without overlap are not comparable draw by
    draw.

    Args:
        device: The CUDA device of the updates.
        seed: Seed of :attr:`generator`.

    Raises:
        ValueError: If ``device`` is not a CUDA device.
    """

    def __init__(self, device: torch.device, seed: int) -> None:
        if device.type != "cuda":
            raise ValueError(f"overlap needs a CUDA device, got {device}")
        self.generator = torch.Generator(device).manual_seed(seed)
        self._main = torch.cuda.current_stream(device)
        self._stream = torch.cuda.Stream(device)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending: Future[None] | None = None

    def start(self, run_updates: Callable[[], None], alone: bool = False) -> None:
        """Start ``run_updates`` on the update stream; ``alone``: wait for it right away
        (e.g. the first updates, which compile)."""
        self.wait()
        self._stream.wait_stream(self._main)

        def job() -> None:
            with torch.cuda.stream(self._stream):
                run_updates()

        self._pending = self._pool.submit(job)
        if alone:
            self.wait()

    def wait(self) -> None:
        """Wait for the started updates; later work on the main stream sees their results."""
        if self._pending is None:
            return
        pending, self._pending = self._pending, None
        pending.result()
        self._main.wait_stream(self._stream)

    def close(self) -> None:
        """Wait for running updates and stop the thread."""
        try:
            self.wait()
        finally:
            self._pool.shutdown()
