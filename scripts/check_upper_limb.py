#!/usr/bin/env python3
"""Check the original upper limb registrations on CPU and optionally CUDA."""

from __future__ import annotations

import argparse

import myo_sim
import numpy as np

from myosuite import make_env, myosuite_env_suite


def _check_cuda(name: str, actions: int, observations: int, control_s: float) -> None:
    import torch

    gpu = make_env(name, backend="mjlab", device="cuda:0", num_envs=4)
    try:
        gpu.reset(seed=42)
        batch = torch.zeros((4, actions), device="cuda:0")
        out, rewards, *_ = gpu.step(batch)
        if out["actor"].shape != (4, observations):
            raise ValueError(
                f"{name}: unexpected observation shape {out['actor'].shape}"
            )
        if not torch.isfinite(out["actor"]).all() or not torch.isfinite(rewards).all():
            raise FloatingPointError(f"{name}: nonfinite CUDA output")
        np.testing.assert_allclose(
            gpu.unwrapped.step_dt, control_s, rtol=0, atol=1e-9, err_msg=name
        )
    finally:
        gpu.close()


def main() -> None:
    """Check observation dimensions, control intervals and finite outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="Also step four CUDA worlds."
    )
    args = parser.parse_args()
    if myo_sim.__version__ != "0.2.5":
        parser.error("Use scripts/run_legacy.py --check to select myo-sim 0.2.5.")
    families = (
        "ElbowPose1D6M",
        "FingerPose",
        "FingerReach",
        "ArmReach",
        "HandPose",
        "HandReach",
    )
    tasks = [name for name in myosuite_env_suite if any(f in name for f in families)]
    if len(tasks) != 90:
        raise ValueError(f"Expected 90 upper limb registrations, found {len(tasks)}.")
    for name in tasks:
        with make_env(name) as cpu:
            cpu.reset(seed=42)
            action = np.zeros(cpu.action_space.shape, dtype=np.float32)
            start = cpu.unwrapped.data.time
            obs, reward, *_ = cpu.step(action)
            control_s = cpu.unwrapped.data.time - start
            if not np.isfinite(obs).all() or not np.isfinite(reward):
                raise FloatingPointError(f"{name}: nonfinite CPU output")
        if args.cuda:
            _check_cuda(name, action.size, obs.size, control_s)
    backend = "CPU and CUDA" if args.cuda else "CPU"
    print(
        f"{len(tasks)} registrations passed on {backend} with myo-sim {myo_sim.__version__}"
    )


if __name__ == "__main__":
    main()
