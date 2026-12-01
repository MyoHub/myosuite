# Continuous Gaussian distributional Huber critic updates and DEM regularization adapted
# from FastDSAC (see training/sac/LICENSE); MyoSuite trainer, CLI, evaluation, and ONNX
# integration by MyoSuite Authors (Apache-2.0).
"""Canonical Soft Actor-Critic (SAC) trainer for MyoSuite CPU and ``mjlab`` environments."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import random
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import resource
except ImportError:  # pragma: no cover - unavailable on Windows
    resource = None  # type: ignore[assignment]

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.amp import GradScaler, autocast

import myosuite  # noqa: F401
from myosuite.utils.checkpoint_manifest import write_manifest

try:
    from myosuite.utils.deployment_manifest import (
        env_deployment_manifest,
        write_deployment_manifest,
    )
except ImportError as exc:  # pragma: no cover - guards pre-3.2 PyPI installs
    raise ImportError(
        "myosuite-sac requires MyoSuite installed from the same checkout (or >=3.2) "
        "with myosuite.utils.deployment_manifest; run `pip install -e .` at the repo root first."
    ) from exc
from myosuite.utils.onnxruntime_utils import require_onnxruntime
from myosuite_sac.buffer import EmpiricalNormalization, SimpleReplayBuffer
from myosuite_sac.env import SACVecEnv, scale_unit_actions
from myosuite_sac.networks import GaussianDistCritic, SACActor, ZetaNoiseSampler


def get_peak_rss_mb() -> float | None:
    """Return process peak resident set size in MiB, or ``None`` if unavailable."""
    if resource is None:
        return None
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(rss / divisor, 2)


@dataclass
class SACConfig:
    """Configuration for canonical SAC training on a registered MyoSuite environment."""

    env_id: str = "myoElbowPose1D6MRandom-v0"
    backend: Literal["cpu", "mjlab"] = "cpu"
    cpu_vec_mode: Literal["sync", "async"] = "sync"
    run_dir: Path | None = None
    seed: int = 1
    device: str = "auto"
    num_envs: int = 4
    max_global_steps: int = 5_000
    buffer_size: int = 4_096  # transitions stored per parallel environment
    batch_size: int | None = None
    learning_starts: int = 16
    num_updates: int | None = None
    policy_frequency: int = 2
    num_steps: int = 3
    gamma: float | None = None
    tau: float = 0.005
    tau_b: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    weight_decay: float = 0.01
    lr_end_factor: float = 1.0
    actor_hidden_dim: int | None = None
    critic_hidden_dim: int | None = None
    use_hypersphere_norm: bool = True
    obs_normalization: bool = True
    reward_scale: float = 0.2
    huber_delta: float = 50.0
    alpha_init: float | None = None
    scale_alpha_by_action_dim: bool = False
    target_entropy_ratio: float = 0.5
    target_sigma: float | None = None
    use_dem: bool = True
    dem_temperature: float = 1.0
    dem_logit_clip: float = 3.0
    zeta_mu: float = 2.0
    zeta_max: int = 16
    init_std: float = 0.35
    scale_min: float = 0.5
    scale_max: float = 1.5
    log_std_min: float = -10.0
    log_std_max: float = 2.0
    amp: bool = True
    amp_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    compile: bool = False
    obs_store_dtype: Literal["float32", "float16"] = "float32"
    eval_episodes: int = 4
    eval_every: int = 0
    eval_mimic_clips: int = 10  # -1 evaluates all clips in the motion library
    log_every: int = 100
    export_onnx: bool = True


def _resolve_device(device_spec: str, backend: str) -> torch.device:
    if device_spec != "auto":
        return torch.device(device_spec)
    if backend == "mjlab" and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def evaluate_policy_cpu(
    env_id: str,
    act_fn: Callable[[np.ndarray], np.ndarray],
    *,
    episodes: int,
    seed: int,
    mimic_clips: int = 0,
) -> dict[str, Any]:
    """Evaluate an ``obs -> env_action`` callable on fresh seeded CPU episodes (`#953`)."""
    from myosuite import make_env
    from myosuite.envs.myo.tasks.mimic.tracking.metrics import (
        evaluate as evaluate_mimic,
    )
    from myosuite.utils.sb3_sweep import solved_from_info

    if episodes <= 0 and mimic_clips == 0:
        return {
            "mean_return": 0.0,
            "final_solved_rate": 0.0,
            "any_step_solved_rate": 0.0,
            "mean_episode_length": 0.0,
        }
    env = make_env(env_id, backend="cpu")
    returns: list[float] = []
    final_solved: list[float] = []
    any_solved: list[float] = []
    lengths: list[int] = []
    try:
        low = np.asarray(env.action_space.low, dtype=np.float32)
        high = np.asarray(env.action_space.high, dtype=np.float32)

        def _clipped_act(obs_np: np.ndarray) -> np.ndarray:
            raw = np.asarray(
                act_fn(np.asarray(obs_np, dtype=np.float32)), dtype=np.float32
            ).reshape(-1)
            return np.clip(raw, low, high)

        for ep in range(max(0, episodes)):
            obs, _ = env.reset(seed=seed + 10_000 + ep)
            ep_ret = 0.0
            ep_final = 0.0
            ep_any = False
            ep_len = 0
            done = False
            while not done:
                obs, rew, term, trunc, info = env.step(_clipped_act(obs))
                ep_ret += float(rew)
                step_solved = float(bool(solved_from_info(info)))
                ep_final = step_solved
                ep_any = ep_any or (step_solved > 0.0)
                ep_len += 1
                done = bool(term or trunc)
            returns.append(ep_ret)
            final_solved.append(ep_final)
            any_solved.append(float(ep_any))
            lengths.append(ep_len)
        out: dict[str, Any] = {
            "mean_return": float(np.mean(returns)) if returns else 0.0,
            "final_solved_rate": float(np.mean(final_solved)) if final_solved else 0.0,
            "any_step_solved_rate": float(np.mean(any_solved)) if any_solved else 0.0,
            "mean_episode_length": float(np.mean(lengths)) if lengths else 0.0,
        }
        if mimic_clips != 0 and env_id == "myoMimic-v0":
            total_clips = len(env.unwrapped.motion.names)
            n_clips = total_clips if mimic_clips < 0 else min(mimic_clips, total_clips)
            report = evaluate_mimic(_clipped_act, env, clips=range(n_clips))
            out["mimic_eval"] = {
                "n_clips": n_clips,
                "total_clips": total_clips,
                "norm_return": float(report["norm_return"]),
                "tracked_to_end": float(report["tracked_to_end"]),
                "mpjpe_mm": float(report["mpjpe_mm"]),
            }
        return out
    finally:
        env.close()


@torch.no_grad()
def evaluate_actor(
    *,
    env_id: str,
    actor: SACActor,
    obs_normalizer: EmpiricalNormalization | None,
    action_low: torch.Tensor,
    action_high: torch.Tensor,
    episodes: int,
    seed: int,
    device: torch.device,
    mimic_clips: int = 0,
) -> dict[str, Any]:
    """Evaluate deterministic SAC actor via :func:`evaluate_policy_cpu`."""
    was_training = actor.training
    actor.eval()
    act_lo = action_low.to(device=device, dtype=torch.float32)
    act_hi = action_high.to(device=device, dtype=torch.float32)
    try:

        def _act_fn(obs_np: np.ndarray) -> np.ndarray:
            obs_t = torch.as_tensor(
                obs_np, dtype=torch.float32, device=device
            ).unsqueeze(0)
            norm_obs = (
                obs_normalizer(obs_t, update=False)
                if obs_normalizer is not None
                else obs_t
            )
            unit = actor.deterministic_action(norm_obs)
            return scale_unit_actions(unit, act_lo, act_hi)[0].detach().cpu().numpy()

        return evaluate_policy_cpu(
            env_id=env_id,
            act_fn=_act_fn,
            episodes=episodes,
            seed=seed,
            mimic_clips=mimic_clips,
        )
    finally:
        if was_training:
            actor.train()


def _check_onnx_export_deps() -> None:
    if importlib.util.find_spec("onnx") is None:
        raise ImportError(
            "SAC ONNX export (`export_onnx=True`) requires `onnx` and `onnxruntime`. "
            "Install `pip install -e '.[onnx]' onnx` or pass `--no-export-onnx`."
        )
    require_onnxruntime()
    from myosuite_sac import onnx_export  # noqa: F401, PLC0415


def train_sac(cfg: SACConfig) -> dict[str, Any]:
    """Run SAC training and save native ``.pt`` (and optional ``.onnx``) artifacts."""
    max_tanh_sigma = 2.0 / math.sqrt(2.0 * math.pi * math.e)
    if cfg.target_sigma is not None and not (
        0.0 < float(cfg.target_sigma) < max_tanh_sigma
    ):
        raise ValueError(
            f"Expected 0 < target_sigma < {max_tanh_sigma:.5f} (pre-tanh Gaussian target within tanh max entropy ln 2), got {cfg.target_sigma}"
        )
    if cfg.num_envs < 1:
        raise ValueError(f"Expected num_envs >= 1, got {cfg.num_envs}")
    if cfg.num_steps < 1:
        raise ValueError(f"Expected num_steps >= 1, got {cfg.num_steps}")
    if cfg.policy_frequency < 1:
        raise ValueError(f"Expected policy_frequency >= 1, got {cfg.policy_frequency}")
    if not (0.0 < cfg.lr_end_factor <= 1.0):
        raise ValueError(f"Expected 0 < lr_end_factor <= 1.0, got {cfg.lr_end_factor}")

    run_dir = (
        Path(cfg.run_dir)
        if cfg.run_dir is not None
        else Path("logs/sac") / f"{cfg.env_id}_{cfg.backend}_s{cfg.seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if cfg.export_onnx:
        _check_onnx_export_deps()
    device = _resolve_device(cfg.device, cfg.backend)
    if device.type == "cuda":
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    resolved_batch_size = (
        cfg.batch_size
        if cfg.batch_size is not None
        else (4_096 if cfg.backend == "mjlab" else 256)
    )
    resolved_num_updates = (
        cfg.num_updates
        if cfg.num_updates is not None
        else (8 if cfg.backend == "mjlab" else 2)
    )
    if resolved_batch_size < 1:
        raise ValueError(f"Expected batch_size >= 1, got {resolved_batch_size}")
    if resolved_num_updates < 1:
        raise ValueError(f"Expected num_updates >= 1, got {resolved_num_updates}")

    batch_per_env = max(1, resolved_batch_size // cfg.num_envs)
    effective_batch_size = batch_per_env * cfg.num_envs
    use_amp = bool(cfg.amp and device.type == "cuda" and effective_batch_size >= 512)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    scaler = GradScaler(
        device=device.type if device.type == "cuda" else "cpu",
        enabled=(use_amp and amp_dtype == torch.float16),
    )

    envs = SACVecEnv(
        cfg.env_id,
        backend=cfg.backend,
        num_envs=cfg.num_envs,
        device=device,
        seed=cfg.seed,
        cpu_vec_mode=cfg.cpu_vec_mode,
    )
    try:
        n_obs, n_act = envs.num_obs, envs.num_actions
        low_dof = n_act <= 16
        actor_hidden_dim = (
            cfg.actor_hidden_dim
            if cfg.actor_hidden_dim is not None
            else (256 if low_dof else 512)
        )
        critic_hidden_dim = (
            cfg.critic_hidden_dim
            if cfg.critic_hidden_dim is not None
            else (512 if low_dof else 1024)
        )
        gamma = cfg.gamma if cfg.gamma is not None else (0.97 if low_dof else 0.99)
        base_alpha_init = (
            cfg.alpha_init
            if cfg.alpha_init is not None
            else (0.05 if low_dof else 0.02)
        )
        effective_alpha_init = (
            float(base_alpha_init) / float(max(1, n_act))
            if cfg.scale_alpha_by_action_dim
            else float(base_alpha_init)
        )
        if cfg.target_sigma is not None:
            target_entropy = (
                0.5
                * float(n_act)
                * math.log(2.0 * math.pi * math.e * float(cfg.target_sigma) ** 2)
            )
        else:
            target_entropy = -float(n_act) * float(cfg.target_entropy_ratio)

        obs_normalizer = (
            EmpiricalNormalization(shape=n_obs, device=device)
            if cfg.obs_normalization
            else None
        )
        actor = SACActor(
            n_obs=n_obs,
            n_act=n_act,
            num_envs=cfg.num_envs,
            hidden_dim=actor_hidden_dim,
            init_std=cfg.init_std,
            log_std_min=cfg.log_std_min,
            log_std_max=cfg.log_std_max,
            use_dem=cfg.use_dem,
            dem_temperature=cfg.dem_temperature,
            dem_logit_clip=cfg.dem_logit_clip,
            use_hypersphere_norm=cfg.use_hypersphere_norm,
            scale_min=cfg.scale_min,
            scale_max=cfg.scale_max,
            device=device,
        )
        qnet = GaussianDistCritic(
            n_obs=n_obs,
            n_act=n_act,
            hidden_dim=critic_hidden_dim,
            use_hypersphere_norm=cfg.use_hypersphere_norm,
            device=device,
        )
        qnet_target = copy.deepcopy(qnet)
        qnet_target.load_state_dict(qnet.state_dict())
        noise_sampler = ZetaNoiseSampler(
            num_envs=cfg.num_envs,
            action_dim=n_act,
            zeta_mu=cfg.zeta_mu,
            zeta_max=cfg.zeta_max,
            device=device,
        )

        use_fused = device.type == "cuda" and torch.cuda.is_available()
        use_foreach = not use_fused
        q_optimizer = optim.AdamW(
            qnet.parameters(),
            lr=cfg.critic_lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
            fused=use_fused,
            foreach=use_foreach,
        )
        log_alpha = nn.Parameter(
            torch.tensor(
                [math.log(max(effective_alpha_init, 1e-8))],
                dtype=torch.float32,
                device=device,
            )
        )
        actor_params = list(actor.parameters())
        policy_optimizer = optim.AdamW(
            [
                {
                    "params": actor_params,
                    "lr": cfg.actor_lr,
                    "weight_decay": cfg.weight_decay,
                    "betas": (0.9, 0.95),
                },
                {
                    "params": [log_alpha],
                    "lr": cfg.alpha_lr,
                    "weight_decay": 0.0,
                    "betas": (0.9, 0.95),
                },
            ],
            fused=use_fused,
            foreach=use_foreach,
        )

        total_updates = max(1, cfg.max_global_steps * resolved_num_updates)
        warmup_steps = max(1, int(0.02 * total_updates))

        def _lr_scale(step: int) -> float:
            if cfg.lr_end_factor >= 1.0:
                return 1.0
            if step < warmup_steps:
                return 0.5 + 0.5 * (step / warmup_steps)
            prog = min(
                1.0, (step - warmup_steps) / max(1, total_updates - warmup_steps)
            )
            return cfg.lr_end_factor + (1.0 - cfg.lr_end_factor) * 0.5 * (
                1.0 + math.cos(math.pi * prog)
            )

        src_params = list(qnet.parameters())
        tgt_params = list(qnet_target.parameters())
        mean_std = torch.zeros(2, dtype=torch.float32, device=device)
        mean_std_init = torch.zeros((), dtype=torch.bool, device=device)

        obs_dtype = torch.float16 if cfg.obs_store_dtype == "float16" else torch.float32
        buffer_size = max(cfg.num_steps + 1, cfg.buffer_size)
        rb = SimpleReplayBuffer(
            n_env=cfg.num_envs,
            buffer_size=buffer_size,
            n_obs=n_obs,
            n_act=n_act,
            n_steps=cfg.num_steps,
            gamma=gamma,
            device=device,
            obs_dtype=obs_dtype,
        )

        actor_fwd = torch.compile(actor) if cfg.compile else actor
        qnet_stacked_fn = (
            torch.compile(qnet.forward_stacked) if cfg.compile else qnet.forward_stacked
        )
        qnet_tgt_stacked_fn = (
            torch.compile(qnet_target.forward_stacked)
            if cfg.compile
            else qnet_target.forward_stacked
        )
        amp_dev = "cuda" if device.type == "cuda" else "cpu"
        if cfg.compile:
            _w_obs = torch.zeros(
                (effective_batch_size, n_obs), dtype=torch.float32, device=device
            )
            with autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_amp):
                _w_act, _w_lp = actor_fwd(_w_obs)
                _w_qm, _w_qs = qnet_stacked_fn(_w_obs, _w_act)
                (_w_qm.sum() + _w_qs.sum() + _w_lp.sum()).backward()
            actor.zero_grad(set_to_none=True)
            qnet.zero_grad(set_to_none=True)
            with (
                torch.no_grad(),
                autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_amp),
            ):
                _ = qnet_tgt_stacked_fn(_w_obs, _w_act.detach())
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        critic_step = 0

        def _update_critic(data: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal critic_step
            if cfg.lr_end_factor < 1.0:
                q_optimizer.param_groups[0]["lr"] = cfg.critic_lr * _lr_scale(
                    critic_step
                )
            critic_step += 1

            obs_b = data["observations"]
            next_obs_b = data["next"]["observations"]
            act_b = data["actions"]
            rewards_b = data["next"]["rewards"] * cfg.reward_scale
            dones_b = data["next"]["dones"].bool()
            trunc_b = data["next"]["truncations"].bool()
            bootstrap = (trunc_b | ~dones_b).float()
            discount = gamma ** data["next"]["effective_n_steps"]

            with autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_amp):
                q_means, q_stds = qnet_stacked_fn(obs_b, act_b)
                with torch.no_grad():
                    batch_std = q_stds.detach().float().mean(dim=1)
                    updated_std = torch.where(
                        mean_std_init,
                        (1.0 - cfg.tau_b) * mean_std + cfg.tau_b * batch_std,
                        batch_std,
                    )
                    mean_std.copy_(updated_std)
                    mean_std_init.fill_(True)

                    next_act, next_log_pi = actor_fwd(next_obs_b)
                    next_means, next_stds = qnet_tgt_stacked_fn(next_obs_b, next_act)
                    z = torch.randn_like(next_means).clamp(-3.0, 3.0)
                    next_samples = next_means + z * next_stds
                    q_next = torch.minimum(next_means[0], next_means[1])
                    q_next_sample = torch.where(
                        next_means[0] < next_means[1],
                        next_samples[0],
                        next_samples[1],
                    )
                    alpha_val = log_alpha.exp().detach()
                    td_mean = rewards_b + discount * bootstrap * (
                        q_next - alpha_val * next_log_pi
                    )
                    td_sample = rewards_b + discount * bootstrap * (
                        q_next_sample - alpha_val * next_log_pi
                    )

                q_stds_det = q_stds.detach().clamp_min(0.0)
                ratios = (
                    mean_std.unsqueeze(1).square()
                    / (q_stds_det.square() + qnet.std_bias)
                ).clamp(0.1, 10.0)
                err = q_means - td_mean.unsqueeze(0)
                abs_err = err.abs()
                mean_huber = torch.where(
                    abs_err < cfg.huber_delta,
                    0.5 * err.square(),
                    cfg.huber_delta * (abs_err - 0.5 * cfg.huber_delta),
                )
                s_abs = (q_means.detach() - td_sample.unsqueeze(0)).abs()
                sample_huber = torch.where(
                    s_abs < cfg.huber_delta,
                    0.5 * s_abs.square(),
                    cfg.huber_delta * (s_abs - 0.5 * cfg.huber_delta),
                )
                std_term = (
                    q_stds
                    * (q_stds_det.square() - sample_huber)
                    / (q_stds_det + qnet.std_bias)
                )
                qf_loss = (ratios * (mean_huber + std_term)).mean(dim=1).sum()

            q_optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(qf_loss).backward()
                scaler.step(q_optimizer)
                scaler.update()
            else:
                qf_loss.backward()
                q_optimizer.step()

            with torch.no_grad():
                torch._foreach_lerp_(tgt_params, src_params, cfg.tau)
            return qf_loss.detach(), q_means.detach().float().mean()

        def _update_actor_and_alpha(
            data: dict[str, Any],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if cfg.lr_end_factor < 1.0:
                scale = _lr_scale(critic_step)
                policy_optimizer.param_groups[0]["lr"] = cfg.actor_lr * scale
                policy_optimizer.param_groups[1]["lr"] = cfg.alpha_lr * scale
            obs_b = data["observations"]

            with autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_amp):
                pi_act, log_pi = actor_fwd(obs_b)
                q_means, _ = qnet_stacked_fn(obs_b, pi_act)
                q_min = torch.minimum(q_means[0], q_means[1])
                alpha_detached = log_alpha.exp().detach()
                actor_loss = (alpha_detached * log_pi - q_min).mean()
                alpha_loss = -(
                    log_alpha.exp() * (log_pi.detach() + target_entropy)
                ).mean()
                joint_loss = actor_loss + alpha_loss

            policy_optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(joint_loss).backward(inputs=[*actor_params, log_alpha])
                scaler.step(policy_optimizer)
                scaler.update()
            else:
                joint_loss.backward(inputs=[*actor_params, log_alpha])
                policy_optimizer.step()
            with torch.no_grad():
                log_alpha.clamp_(min=-20.0, max=5.0)
            return actor_loss.detach(), log_alpha.exp().detach()

        obs = envs.reset()
        dones: torch.Tensor | None = None
        updates = 0
        last_qf_loss = torch.zeros((), device=device)
        last_q_mean = torch.zeros((), device=device)
        last_actor_loss = torch.zeros((), device=device)
        last_alpha = log_alpha.exp().detach().squeeze(0)
        learning_curve: list[dict[str, Any]] = []
        has_cpu_env = cfg.env_id in myosuite.gym_registry_specs()

        train_wall_s = 0.0
        t_seg = time.perf_counter()

        for global_step in range(cfg.max_global_steps):
            with torch.no_grad():
                norm_obs = (
                    obs_normalizer(obs, update=True)
                    if obs_normalizer is not None
                    else obs
                )
                if global_step < cfg.learning_starts:
                    actions = torch.empty(
                        (cfg.num_envs, n_act), dtype=torch.float32, device=device
                    ).uniform_(-1.0, 1.0)
                else:
                    actions = actor.explore(
                        norm_obs, noise_sampler=noise_sampler, dones=dones
                    )

            next_obs, rewards, next_dones, infos = envs.step(actions)
            truncations = infos["time_outs"]
            true_next_obs = infos["terminal_obs"]

            rb.extend(
                {
                    "observations": obs,
                    "actions": actions,
                    "next": {
                        "observations": true_next_obs,
                        "rewards": rewards,
                        "truncations": truncations,
                        "dones": next_dones,
                    },
                }
            )
            obs = next_obs
            dones = next_dones

            if global_step >= cfg.learning_starts:
                for _upd_idx in range(resolved_num_updates):
                    raw_batch = rb.sample(batch_per_env)
                    if obs_normalizer is not None:
                        with torch.no_grad():
                            raw_batch["observations"] = obs_normalizer(
                                raw_batch["observations"], update=False
                            )
                            raw_batch["next"]["observations"] = obs_normalizer(
                                raw_batch["next"]["observations"], update=False
                            )
                    last_qf_loss, last_q_mean = _update_critic(raw_batch)
                    updates += 1
                    if (updates % cfg.policy_frequency) == 0:
                        last_actor_loss, alpha_t = _update_actor_and_alpha(raw_batch)
                        last_alpha = alpha_t.squeeze(0)

            step_num = global_step + 1
            if cfg.log_every > 0 and step_num % cfg.log_every == 0:
                elapsed = train_wall_s + (time.perf_counter() - t_seg)
                sps = (step_num * cfg.num_envs) / max(elapsed, 1e-8)
                print(
                    f"[SAC] step={step_num}/{cfg.max_global_steps} "
                    f"env_steps={step_num * cfg.num_envs} sps={sps:.0f} "
                    f"q={float(last_q_mean.item()):.3f} "
                    f"alpha={float(last_alpha.item()):.5f}",
                    flush=True,
                )

            if (
                cfg.eval_every > 0
                and cfg.eval_episodes > 0
                and has_cpu_env
                and step_num % cfg.eval_every == 0
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                train_wall_s += time.perf_counter() - t_seg
                ev = evaluate_actor(
                    env_id=cfg.env_id,
                    actor=actor,
                    obs_normalizer=obs_normalizer,
                    action_low=envs.action_low,
                    action_high=envs.action_high,
                    episodes=cfg.eval_episodes,
                    seed=cfg.seed,
                    device=device,
                )
                learning_curve.append(
                    {
                        "global_step": step_num,
                        "env_steps": step_num * cfg.num_envs,
                        "wall_s": round(train_wall_s, 4),
                        **ev,
                    }
                )
                t_seg = time.perf_counter()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - t_seg
        peak_torch_cuda_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
            if device.type == "cuda"
            else 0.0
        )
        peak_rss_mb = get_peak_rss_mb()

        ckpt_path = run_dir / "model_final.pt"
        cfg_dict = {
            **asdict(cfg),
            "run_dir": str(run_dir),
            "resolved_gamma": gamma,
            "resolved_actor_hidden_dim": actor_hidden_dim,
            "resolved_critic_hidden_dim": critic_hidden_dim,
            "resolved_alpha_init": effective_alpha_init,
            "resolved_target_entropy": target_entropy,
            "resolved_batch_size": resolved_batch_size,
            "resolved_num_updates": resolved_num_updates,
            "effective_batch_size": effective_batch_size,
        }
        torch.save(
            {
                "actor": actor.state_dict(),
                "qnet": qnet.state_dict(),
                "qnet_target": qnet_target.state_dict(),
                "log_alpha": log_alpha.detach().cpu(),
                "mean_std": mean_std.detach().cpu(),
                "obs_normalizer": (
                    obs_normalizer.state_dict() if obs_normalizer is not None else None
                ),
                "action_low": envs.action_low.detach().cpu(),
                "action_high": envs.action_high.detach().cpu(),
                "obs_dim": n_obs,
                "act_dim": n_act,
                "global_step": cfg.max_global_steps,
                "updates": updates,
                "train_wall_s": train_wall_s,
                "config": cfg_dict,
            },
            ckpt_path,
        )
        (run_dir / "config.json").write_text(
            json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8"
        )

        onnx_target = run_dir / "model_final.onnx"
        onnx_path: Path | None = None
        if cfg.export_onnx:
            from myosuite_sac.onnx_export import export_sac_onnx_bundle

            onnx_path = export_sac_onnx_bundle(
                actor=actor,
                obs_normalizer=obs_normalizer,
                action_low=envs.action_low,
                action_high=envs.action_high,
                obs_dim=n_obs,
                act_dim=n_act,
                checkpoint_path=ckpt_path,
                output_path=onnx_target,
                task_id=cfg.env_id,
                global_step=cfg.max_global_steps,
            )
        else:
            onnx_target.unlink(missing_ok=True)
            Path(f"{onnx_target}.manifest.json").unlink(missing_ok=True)

        total_env_steps = cfg.max_global_steps * cfg.num_envs
        summary: dict[str, Any] = {
            "env_id": cfg.env_id,
            "backend": cfg.backend,
            "seed": cfg.seed,
            "global_steps": cfg.max_global_steps,
            "env_steps": total_env_steps,
            "updates": updates,
            "train_wall_s": train_wall_s,
            "steps_per_sec": total_env_steps / max(train_wall_s, 1e-8),
            "peak_torch_cuda_mb": peak_torch_cuda_mb,
            "peak_rss_mb": peak_rss_mb,
            "eval_episodes": cfg.eval_episodes if has_cpu_env else 0,
            "eval_return": None,
            "eval_solved_rate": None,
            "eval_any_step_solved_rate": None,
            "eval_episode_length": None,
            "learning_curve": learning_curve,
            "checkpoint": str(ckpt_path),
            "onnx_bundle": str(onnx_path) if onnx_path is not None else None,
            "manifest": None,
            "last_qf_loss": float(last_qf_loss.item()),
            "last_q_mean": float(last_q_mean.item()),
            "last_actor_loss": float(last_actor_loss.item()),
            "last_alpha": float(last_alpha.item()),
        }
        if not has_cpu_env and cfg.eval_episodes > 0:
            summary["eval_skipped_reason"] = (
                f"No CPU Gymnasium registration for {cfg.env_id!r}"
            )
        summary_path = run_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        eval_solved: float | None = None
        if cfg.eval_episodes > 0 and has_cpu_env:
            mimic_c = cfg.eval_mimic_clips if cfg.env_id == "myoMimic-v0" else 0
            if (
                learning_curve
                and learning_curve[-1]["global_step"] == cfg.max_global_steps
            ):
                ev_final = dict(learning_curve[-1])
                if mimic_c != 0:
                    ev_m = evaluate_actor(
                        env_id=cfg.env_id,
                        actor=actor,
                        obs_normalizer=obs_normalizer,
                        action_low=envs.action_low,
                        action_high=envs.action_high,
                        episodes=0,
                        seed=cfg.seed,
                        device=device,
                        mimic_clips=mimic_c,
                    )
                    if "mimic_eval" in ev_m:
                        ev_final["mimic_eval"] = ev_m["mimic_eval"]
            else:
                ev_final = evaluate_actor(
                    env_id=cfg.env_id,
                    actor=actor,
                    obs_normalizer=obs_normalizer,
                    action_low=envs.action_low,
                    action_high=envs.action_high,
                    episodes=cfg.eval_episodes,
                    seed=cfg.seed,
                    device=device,
                    mimic_clips=mimic_c,
                )
            eval_solved = ev_final["final_solved_rate"]
            summary["eval_return"] = ev_final["mean_return"]
            summary["eval_solved_rate"] = ev_final["final_solved_rate"]
            summary["eval_any_step_solved_rate"] = ev_final["any_step_solved_rate"]
            summary["eval_episode_length"] = ev_final["mean_episode_length"]
            if "mimic_eval" in ev_final:
                summary["mimic_eval"] = ev_final["mimic_eval"]

        success_pct = (
            None
            if eval_solved is None or cfg.env_id == "myoMimic-v0"
            else round(100.0 * eval_solved, 2)
        )
        if has_cpu_env:
            from myosuite import make_env

            manifest_env = make_env(cfg.env_id, backend="cpu")
            try:
                cpu_obs_shape = tuple(manifest_env.observation_space.shape or ())
                cpu_act_shape = tuple(manifest_env.action_space.shape or ())
                if cpu_obs_shape != (n_obs,) or cpu_act_shape != (n_act,):
                    raise ValueError(
                        f"CPU/mjlab contract mismatch for {cfg.env_id!r}: "
                        f"trained ({n_obs}, {n_act}) vs CPU {cpu_obs_shape}/{cpu_act_shape}"
                    )
                manifest_path = write_manifest(
                    run_dir,
                    cfg.env_id,
                    steps=total_env_steps,
                    success=success_pct,
                    env=manifest_env,
                )
                if onnx_path is not None:
                    write_deployment_manifest(
                        onnx_path,
                        env_deployment_manifest(
                            manifest_env, artifacts={onnx_path.name: onnx_path}
                        ),
                    )
            finally:
                manifest_env.close()
        else:
            step_dt = getattr(
                getattr(envs._mjlab_env, "unwrapped", None), "step_dt", None
            )
            manifest_path = write_manifest(
                run_dir,
                cfg.env_id,
                steps=total_env_steps,
                success=success_pct,
                contract={
                    "obs_shape": [n_obs],
                    "action_shape": [n_act],
                    "ctrl_dt": None if step_dt is None else round(float(step_dt), 6),
                },
            )
        summary["manifest"] = str(manifest_path)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        envs.close()


def cli(argv: list[str] | None = None) -> int:
    """CLI entry point for ``myosuite-sac``."""
    cfg = tyro.cli(SACConfig, args=argv)
    summary = train_sac(cfg)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "learning_curve"}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
