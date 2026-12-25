"""Train a Stable-Baselines3 policy on one MyoSuite env on the CPU.

The CPU counterpart of ``scripts/train_mjlab.py``::

    python scripts/train_sb3.py myoElbowPose1D6MRandom-v0 --timesteps 500000
    python scripts/train_sb3.py myoLegWalk-v0 --algo sac --n-envs 4 --tensorboard logs/tb

Saves ``<out>.zip`` (default ``logs/sb3/<env_id>/model``) and, with ``--normalize``,
``<out>_vecnormalize.pkl``. Afterwards it scores the deterministic policy: mean return
and the share of episodes that are solved on their final step.

``--snapshot-freq N`` also saves the policy every N steps to ``<out>_snapshots/``, for a
mixture of snapshots (``myosuite.utils.policy_mixture``). The folder must be new or
empty, so that it holds one run.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecNormalize,
)

import gymnasium as gym
import myosuite  # noqa: F401  (registers the envs)
from myosuite import make_env

ALGOS = {"ppo": PPO, "sac": SAC, "td3": TD3}


def _terminate_workers(env: SubprocVecEnv) -> None:
    for process in getattr(env, "processes", ()):
        if process.is_alive():
            process.terminate()
    for process in getattr(env, "processes", ()):
        process.join()
    for remote in (*getattr(env, "remotes", ()), *getattr(env, "work_remotes", ())):
        remote.close()
    env.closed = True


class _SpawnVecEnv(SubprocVecEnv):
    def __init__(self, env_fns: list[Callable[[], gym.Env]]) -> None:
        try:
            super().__init__(env_fns, start_method="spawn")
        except BaseException:
            _terminate_workers(self)
            raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("env_id", nargs="?", default="myoElbowPose1D6MRandom-v0")
    p.add_argument("--algo", choices=sorted(ALGOS), default="ppo")
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=1, help="Number of CPU envs.")
    p.add_argument(
        "--vec-env",
        choices=("dummy", "subproc"),
        default="dummy",
        help="Serial envs (default) or one spawned worker per env.",
    )
    p.add_argument("--normalize", action="store_true", help="Normalize observations.")
    p.add_argument("--out", type=Path, default=None, help="Output path without .zip.")
    p.add_argument(
        "--tensorboard", type=Path, default=None, help="TensorBoard log dir."
    )
    p.add_argument(
        "--eval-episodes", type=int, default=20, help="0 skips the evaluation."
    )
    p.add_argument(
        "--snapshot-freq",
        type=int,
        default=0,
        help="Save a snapshot every this many steps to <out>_snapshots/, which must be "
        "new or empty (0: off).",
    )
    args = p.parse_args(argv)
    if args.n_envs < 1:
        p.error("--n-envs must be positive")
    return args


def make_vec_env(
    env_id: str, n_envs: int, seed: int, vec_env: Literal["dummy", "subproc"] = "dummy"
) -> VecEnv:
    """Seeded, monitored vector environment of ``env_id`` (env ``i`` uses ``seed + i``)."""
    if n_envs < 1:
        raise ValueError("n_envs must be positive")

    def factory(rank: int) -> Callable[[], gym.Env]:
        def _init() -> gym.Env:
            env = Monitor(make_env(env_id))
            try:
                env.reset(seed=seed + rank)
            except BaseException:
                env.close()
                raise
            return env

        return _init

    factories = [factory(i) for i in range(n_envs)]
    return _SpawnVecEnv(factories) if vec_env == "subproc" else DummyVecEnv(factories)


def build_model(
    algo: str,
    env: VecEnv,
    *,
    seed: int,
    verbose: int = 0,
    tensorboard_log: str | None = None,
    device: str = "auto",
) -> BaseAlgorithm:
    """The Stable-Baselines3 ``MlpPolicy`` model this script trains (default settings).

    Args:
        algo: ``"ppo"``, ``"sac"`` or ``"td3"``.
        env: Vectorized training environment.
        seed: Seed of the model.
        verbose: Stable-Baselines3 verbosity level.
        tensorboard_log: Folder for TensorBoard logs, if any.
        device: Torch device.

    Returns:
        The untrained model.
    """
    return ALGOS[algo](
        "MlpPolicy",
        env,
        seed=seed,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
        device=device,
    )


def evaluate(
    model, env_id: str, episodes: int, seed: int, vecnorm=None
) -> tuple[float, float]:
    """Mean return and share of episodes solved on the last step (deterministic policy)."""
    env = make_env(env_id)
    returns, solved = [], []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + 10_000 + ep)
            total, info, done = 0.0, {}, False
            while not done:
                net_obs = vecnorm.normalize_obs(obs) if vecnorm is not None else obs
                action, _ = model.predict(net_obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                done = terminated or truncated
            returns.append(total)
            solved.append(float(bool(info.get("solved", False))))
    finally:
        env.close()
    return float(np.mean(returns)), float(np.mean(solved))


def main(argv: list[str] | None = None) -> Path:
    """Train, save and evaluate; returns the path of the saved ``.zip``."""
    args = parse_args(argv)
    out = args.out or Path("logs") / "sb3" / args.env_id / "model"
    snapshot_dir = Path(f"{out}_snapshots")
    if args.snapshot_freq > 0 and snapshot_dir.is_dir() and any(snapshot_dir.iterdir()):
        raise SystemExit(
            f"{snapshot_dir} holds the snapshots of an earlier run: choose another "
            "--out or remove it."
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)

    base_env = env = make_vec_env(args.env_id, args.n_envs, args.seed, args.vec_env)
    failed = True
    try:
        if args.normalize:
            env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = build_model(
            args.algo,
            env,
            seed=args.seed,
            verbose=1,
            tensorboard_log=str(args.tensorboard) if args.tensorboard else None,
        )
        snapshots = (
            CheckpointCallback(
                save_freq=max(args.snapshot_freq // args.n_envs, 1),
                save_path=str(snapshot_dir),
                name_prefix=out.name,
                save_vecnormalize=True,
            )
            if args.snapshot_freq > 0
            else None
        )
        model.learn(total_timesteps=args.timesteps, callback=snapshots)
        model.save(out)
        statistics = Path(f"{out}_vecnormalize.pkl")
        if args.normalize:
            env.save(str(statistics))
        else:  # an earlier run's would be applied to this policy
            statistics.unlink(missing_ok=True)
        print(f"Saved {out}.zip")

        if args.eval_episodes > 0:
            ret, success = evaluate(
                model,
                args.env_id,
                args.eval_episodes,
                args.seed,
                env if args.normalize else None,
            )
            print(
                f"deterministic policy over {args.eval_episodes} episodes: return {ret:.2f}, "
                f"solved on the final step {100 * success:.1f}%"
            )
        failed = False
        return Path(f"{out}.zip")
    finally:
        if failed and isinstance(base_env, SubprocVecEnv):
            # SB3.close() waits for a pending reply, which a failed worker cannot send.
            _terminate_workers(base_env)
        else:
            env.close()


if __name__ == "__main__":
    main()
