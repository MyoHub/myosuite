#!/usr/bin/env python3
"""
Generate parity baselines for all registered MyoSuite environments.

Runs each registered env for N steps with a fixed seed, recording
(obs, rwd, terminated, truncated, info) per step. Results are pickled
to myosuite/tests/parity_baselines/<env_id>.pkl.

These baselines are later used by test_parity.py to verify that refactored
environments produce byte-identical outputs.

Usage:
    python scripts/generate_parity_baselines.py [--n-steps 200] [--seed 42]
    python scripts/generate_parity_baselines.py --env-id myoElbowPose1D6MRandom-v0

Exit codes:
    0 — all baselines generated successfully
    1 — one or more envs failed (logged; others continue)
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
import traceback
from pathlib import Path

import numpy as np

# Ensure the repo root (parent of this scripts/ dir) is first on sys.path so
# that the in-tree myosuite is used, not any installed version.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Import myosuite at module level to trigger all env registrations
import myosuite  # noqa: E402, F401
from myosuite import make_env  # noqa: E402


BASELINE_DIR = Path(__file__).parent.parent / "myosuite" / "tests" / "parity_baselines"
DEFAULT_N_STEPS = 200
# Per-env step counts used unless --n-steps is given. The finger-pose baselines
# stop after their first 100-step episode: the second episode of the seed-42
# action stream is ill-conditioned (a 1e-12 qpos offset at reset grows to 3e-3
# in the obs), so it cannot be compared across platforms.
N_STEPS_OVERRIDES: dict[str, int] = {
    "myoFingerPoseFixed-v0": 100,
    "myoFingerPoseRandom-v0": 100,
}


def _get_all_env_ids() -> list[str]:
    """Return all env IDs registered by importing myosuite."""
    import gymnasium as gym

    # Import myosuite to trigger all registrations
    return [
        env_id
        for env_id in gym.envs.registry.keys()
        if env_id.startswith("myo")
        or env_id.startswith("Myo")
        or env_id.startswith("motor")
    ]


def generate_baseline(
    env_id: str,
    n_steps: int = DEFAULT_N_STEPS,
    seed: int = 42,
    output_dir: Path = BASELINE_DIR,
    *,
    record_controls: bool = False,
) -> bool:
    """Generate and save parity baseline for a single environment.

    Args:
        env_id: Gymnasium environment identifier.
        n_steps: Number of steps to record.
        seed: Random seed for reproducibility.
        output_dir: Directory to write the pickle file.
        record_controls: Save a supplemental numerical replay for existing inputs.

    Returns:
        True on success, False on failure.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{env_id}.pkl"

    env = None
    try:
        import gymnasium as gym

        env = make_env(env_id)
        # Seed the env's internal RNG with the fixed seed for reproducibility.
        # env.reset(seed=seed) does NOT propagate through to env.np_random in
        # the current codebase, so we set np_random.bit_generator.state directly
        # after an unseeded reset to get a deterministic starting RNG state.
        env.reset()
        env.unwrapped.np_random.bit_generator.state = np.random.default_rng(
            seed
        ).bit_generator.state

        rng = np.random.default_rng(seed)

        # Records store the np_random state at the start of each episode plus
        # the actions taken so the test can reproduce the exact trajectory.
        # Plain dicts to avoid pickle class-resolution issues.
        records: list[dict] = []
        controls: list[np.ndarray] = []
        episode_np_state = env.unwrapped.np_random.bit_generator.state
        obs, _ = env.reset()
        is_dict_action = isinstance(env.action_space, gym.spaces.Dict)
        for _ in range(n_steps):
            if is_dict_action:
                action = {
                    agent_id: rng.uniform(sp.low, sp.high).astype(np.float32)
                    for agent_id, sp in env.action_space.spaces.items()
                }
            else:
                action = rng.uniform(
                    env.action_space.low,
                    env.action_space.high,
                ).astype(np.float32)
            obs, rwd, terminated, truncated, info = env.step(action)
            if record_controls:
                controls.append(env.unwrapped.data.ctrl.copy())
            # Strip non-picklable info values
            safe_info = {
                k: v for k, v in info.items() if k not in ("obs_dict", "rwd_dict")
            }
            if is_dict_action:
                records.append(
                    {
                        "action": {
                            k: np.array(v, dtype=np.float32) for k, v in action.items()
                        },
                        "obs": {
                            k: np.array(v, dtype=np.float64) for k, v in obs.items()
                        },
                        "rwd": {k: float(v) for k, v in rwd.items()},
                        "terminated": {k: bool(v) for k, v in terminated.items()},
                        "truncated": {k: bool(v) for k, v in truncated.items()},
                        "info": safe_info,
                        "episode_np_state": episode_np_state,
                    }
                )
                done = any(terminated.values()) or any(truncated.values())
            else:
                records.append(
                    {
                        "action": np.array(action, dtype=np.float32),
                        "obs": np.array(obs, dtype=np.float64),
                        "rwd": float(rwd),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "info": safe_info,
                        "episode_np_state": episode_np_state,
                    }
                )
                done = bool(terminated or truncated)
            if done:
                episode_np_state = env.unwrapped.np_random.bit_generator.state
                obs, _ = env.reset()

        if record_controls:
            source = (BASELINE_DIR / out_path.name).read_bytes()
            for old, new in zip(pickle.loads(source), records, strict=True):
                np.testing.assert_array_equal(old["action"], new["action"])
                for key in ("episode_np_state", "terminated", "truncated"):
                    if old[key] != new[key]:
                        raise ValueError(f"{env_id}: {key} differs from frozen replay")
            out_path = out_path.with_suffix(".npz")
            np.savez_compressed(
                out_path,
                source_sha256=hashlib.sha256(source).hexdigest(),
                ctrl=np.asarray(controls, dtype=np.float32),
                obs=np.stack([row["obs"] for row in records]).astype(np.float32),
                rwd=np.array([row["rwd"] for row in records]),
            )
        else:
            with open(out_path, "wb") as f:
                pickle.dump(records, f, protocol=5)

        print(f"  ✓ {env_id}  ({len(records)} steps → {out_path.name})")
        return True

    except Exception as exc:
        print(f"  ✗ {env_id}: {exc}", file=sys.stderr)
        if "--verbose" in sys.argv:
            traceback.print_exc()
        return False
    finally:
        if env is not None:
            env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help=f"Steps per environment (default: {DEFAULT_N_STEPS}, "
        "or the env's N_STEPS_OVERRIDES entry)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--env-id",
        type=str,
        default=None,
        help="Single env ID to generate (default: all)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASELINE_DIR,
        help=f"Output directory (default: {BASELINE_DIR})",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print full tracebacks on failure"
    )
    parser.add_argument(
        "--record-controls",
        action="store_true",
        help="Write supplemental .npz outputs after checking the frozen inputs and flags",
    )
    args = parser.parse_args()
    if args.record_controls and not args.env_id:
        parser.error("--record-controls requires --env-id")

    if args.env_id:
        env_ids = [args.env_id]
    else:
        print("Discovering registered MyoSuite environments...")
        env_ids = _get_all_env_ids()
        print(f"Found {len(env_ids)} environments.")

    print(f"Generating baselines → {args.output_dir}\n")

    failures = []
    for env_id in sorted(env_ids):
        n_steps = (
            args.n_steps
            if args.n_steps is not None
            else N_STEPS_OVERRIDES.get(env_id, DEFAULT_N_STEPS)
        )
        ok = generate_baseline(
            env_id,
            n_steps=n_steps,
            seed=args.seed,
            output_dir=args.output_dir,
            record_controls=args.record_controls,
        )
        if not ok:
            failures.append(env_id)

    print()
    if failures:
        print(f"FAILED ({len(failures)}/{len(env_ids)}):", file=sys.stderr)
        for fid in failures:
            print(f"  {fid}", file=sys.stderr)
        return 1

    print(f"All {len(env_ids)} baselines generated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
