# Copyright (c) 2026 FastDSAC authors and EIT-EAST-Lab (continuous Gaussian distributional
# critic loss, DEM policy update, and dual entropy update adapted under MIT License;
# see training/fast_dsac/LICENSE).
# Copyright (c) MyoSuite Authors (CLI, environment integration, evaluation, and ONNX export
# licensed under Apache-2.0).
"""FastDSAC off-policy trainer for MyoSuite CPU and ``mjlab`` environments."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import random
import sys
import time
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

import myosuite
from myosuite.utils.checkpoint_manifest import write_manifest
from myosuite.utils.deployment_manifest import (
    env_deployment_manifest,
    write_deployment_manifest,
)
from myosuite.utils.onnxruntime_utils import require_onnxruntime
from myosuite_fastdsac.buffer import (
    EmpiricalNormalization,
    RewardNormalizer,
    SimpleReplayBuffer,
)
from myosuite_fastdsac.env import FastDSACVecEnv, scale_unit_actions
from myosuite_fastdsac.networks import (
    DEMActor,
    GaussianDistCritic,
    LearnedTempDEMActor,
)
from myosuite_fastdsac.presets import get_task_preset


def _peak_rss_mb() -> float | None:
    if resource is None:
        return None
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(rss / divisor, 2)


@dataclass
class FastDSACConfig:
    """Configuration for FastDSAC training on a registered MyoSuite environment."""

    env_id: str = "myoElbowPose1D6MRandom-v0"
    backend: Literal["cpu", "mjlab"] = "cpu"
    cpu_vec_mode: Literal["sync", "async"] = "sync"
    run_dir: Path | None = None
    seed: int = 1
    device: str = "auto"
    num_envs: int = 4
    max_global_steps: int = 5_000
    buffer_size: int = 4_096  # transitions stored per parallel environment
    batch_size: int = 256
    num_updates: int = 2
    policy_frequency: int = 2
    num_steps: int | None = None
    gamma: float | None = None
    tau: float = 0.005
    tau_b: float = 0.005
    critic_learning_rate: float = 3e-4
    actor_learning_rate: float = 3e-4
    alpha_learning_rate: float = 3e-4
    weight_decay: float = 0.01
    tuned_betas: bool = True
    max_grad_norm: float = 0.0
    init_scale: float = 0.01
    actor_hidden_dim: int | None = None
    critic_hidden_dim: int | None = None
    activation: Literal["relu", "gelu", "silu"] = "relu"
    use_layer_norm: bool = False
    use_cdq: bool = True
    obs_normalization: bool = True
    reward_normalization: bool = False
    reward_scale: float | None = None
    alpha_init: float | None = None
    target_entropy_ratio: float | None = None
    log_std_min: float | None = None
    log_std_max: float | None = None
    scale_min: float = 0.01
    scale_max: float = 2.0
    dem_temperature: float = 1.0
    learned_dem_temperature: bool = False
    huber_delta: float = 50.0
    std_bias: float = 1e-6
    learning_starts: int = 16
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
    act_fn: Any,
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
    actor: DEMActor,
    obs_normalizer: EmpiricalNormalization | None,
    action_low: torch.Tensor,
    action_high: torch.Tensor,
    episodes: int,
    seed: int,
    device: torch.device,
    mimic_clips: int = 0,
) -> dict[str, Any]:
    """Evaluate deterministic FastDSAC actor via :func:`evaluate_policy_cpu`."""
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
            "FastDSAC ONNX export (`export_onnx=True`) requires `onnx` and `onnxruntime`. "
            "Install `pip install -e '.[onnx]' onnx` or pass `--no-export-onnx`."
        )
    require_onnxruntime()


def train_fastdsac(cfg: FastDSACConfig) -> dict[str, Any]:
    """Run FastDSAC training and save native ``.pt`` (and optional ``.onnx``) artifacts."""
    preset = get_task_preset(cfg.env_id)
    num_steps = cfg.num_steps if cfg.num_steps is not None else preset.num_steps
    gamma = cfg.gamma if cfg.gamma is not None else preset.gamma
    reward_scale = (
        cfg.reward_scale if cfg.reward_scale is not None else preset.reward_scale
    )
    actor_hidden_dim = (
        cfg.actor_hidden_dim
        if cfg.actor_hidden_dim is not None
        else preset.actor_hidden_dim
    )
    critic_hidden_dim = (
        cfg.critic_hidden_dim
        if cfg.critic_hidden_dim is not None
        else preset.critic_hidden_dim
    )
    alpha_init = cfg.alpha_init if cfg.alpha_init is not None else preset.alpha_init
    target_entropy_ratio = (
        cfg.target_entropy_ratio
        if cfg.target_entropy_ratio is not None
        else preset.target_entropy_ratio
    )
    log_std_min = cfg.log_std_min if cfg.log_std_min is not None else preset.log_std_min
    log_std_max = cfg.log_std_max if cfg.log_std_max is not None else preset.log_std_max

    run_dir = (
        Path(cfg.run_dir)
        if cfg.run_dir is not None
        else Path("logs/fastdsac") / f"{cfg.env_id}_{cfg.backend}_s{cfg.seed}"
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
    batch_per_env = max(1, cfg.batch_size // cfg.num_envs)
    effective_batch_size = batch_per_env * cfg.num_envs
    use_amp = bool(cfg.amp and device.type == "cuda" and effective_batch_size >= 512)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    scaler = GradScaler(
        device=device.type if device.type == "cuda" else "cpu",
        enabled=(use_amp and amp_dtype == torch.float16),
    )

    envs = FastDSACVecEnv(
        cfg.env_id,
        backend=cfg.backend,
        num_envs=cfg.num_envs,
        device=device,
        seed=cfg.seed,
        cpu_vec_mode=cfg.cpu_vec_mode,
    )
    try:
        n_obs, n_act = envs.num_obs, envs.num_actions
        obs_normalizer = (
            EmpiricalNormalization(shape=n_obs, device=device)
            if cfg.obs_normalization
            else None
        )
        reward_normalizer = (
            RewardNormalizer(num_envs=cfg.num_envs, gamma=gamma, device=device)
            if cfg.reward_normalization
            else None
        )

        actor_cls = LearnedTempDEMActor if cfg.learned_dem_temperature else DEMActor
        actor = actor_cls(
            n_obs=n_obs,
            n_act=n_act,
            num_envs=cfg.num_envs,
            hidden_dim=actor_hidden_dim,
            init_scale=cfg.init_scale,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            scale_min=cfg.scale_min,
            scale_max=cfg.scale_max,
            dem_temperature=cfg.dem_temperature,
            activation=cfg.activation,
            use_layer_norm=cfg.use_layer_norm,
            device=device,
        )
        qnet = GaussianDistCritic(
            n_obs=n_obs,
            n_act=n_act,
            hidden_dim=critic_hidden_dim,
            activation=cfg.activation,
            use_layer_norm=cfg.use_layer_norm,
            device=device,
        )
        qnet_target = copy.deepcopy(qnet)
        qnet_target.load_state_dict(qnet.state_dict())

        use_fused = device.type == "cuda" and torch.cuda.is_available()
        use_foreach = not use_fused
        betas = (0.9, 0.95) if cfg.tuned_betas else (0.9, 0.999)
        q_optimizer = optim.AdamW(
            qnet.parameters(),
            lr=cfg.critic_learning_rate,
            weight_decay=cfg.weight_decay,
            betas=betas,
            fused=use_fused,
            foreach=use_foreach,
        )
        target_entropy = -float(n_act) * float(target_entropy_ratio)
        log_alpha = nn.Parameter(
            torch.tensor(
                [math.log(max(alpha_init, 1e-8))], dtype=torch.float32, device=device
            )
        )
        actor_params = list(actor.parameters())
        policy_params = [*actor_params, log_alpha]
        policy_optimizer = optim.AdamW(
            [
                {
                    "params": actor_params,
                    "lr": cfg.actor_learning_rate,
                    "weight_decay": cfg.weight_decay,
                    "betas": betas,
                },
                {
                    "params": [log_alpha],
                    "lr": cfg.alpha_learning_rate,
                    "weight_decay": 0.0,
                    "betas": (0.9, 0.95),
                },
            ],
            fused=use_fused,
            foreach=use_foreach,
        )

        src_params = list(qnet.parameters())
        tgt_params = list(qnet_target.parameters())
        mean_std = torch.zeros(2, dtype=torch.float32, device=device)
        mean_std_init = torch.zeros((), dtype=torch.bool, device=device)

        obs_dtype = torch.float16 if cfg.obs_store_dtype == "float16" else torch.float32
        buffer_size = max(num_steps + 1, cfg.buffer_size)
        rb = SimpleReplayBuffer(
            n_env=cfg.num_envs,
            buffer_size=buffer_size,
            n_obs=n_obs,
            n_act=n_act,
            n_steps=num_steps,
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

        def _update_critic(data: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
            obs_b = data["observations"]
            next_obs_b = data["next"]["observations"]
            act_b = data["actions"]
            rewards_b = data["next"]["rewards"]
            if reward_normalizer is not None:
                rewards_b = reward_normalizer(rewards_b)
            rewards_b = rewards_b * reward_scale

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

                    next_act, next_log_pi, _ = actor_fwd(next_obs_b)
                    next_log_pi_1d = next_log_pi.squeeze(-1)
                    next_means, next_stds = qnet_tgt_stacked_fn(next_obs_b, next_act)
                    z = torch.randn_like(next_means).clamp(-3.0, 3.0)
                    next_samples = next_means + z * next_stds
                    if cfg.use_cdq:
                        q_next = torch.minimum(next_means[0], next_means[1])
                        q_next_sample = torch.where(
                            next_means[0] < next_means[1],
                            next_samples[0],
                            next_samples[1],
                        )
                    else:
                        q_next = 0.5 * (next_means[0] + next_means[1])
                        q_next_sample = 0.5 * (next_samples[0] + next_samples[1])

                    alpha_val = log_alpha.exp()
                    target_q = rewards_b + bootstrap * discount * (
                        q_next - alpha_val * next_log_pi_1d
                    )
                    target_q_sample = rewards_b + bootstrap * discount * (
                        q_next_sample - alpha_val * next_log_pi_1d
                    )

                q_stds_det = q_stds.detach().clamp_min(0.0)
                ratios = (
                    mean_std.unsqueeze(1).square()
                    / (q_stds_det.square() + cfg.std_bias)
                ).clamp(0.1, 10.0)
                err = q_means - target_q.unsqueeze(0)
                abs_err = err.abs()
                mean_huber = torch.where(
                    abs_err < cfg.huber_delta,
                    0.5 * err.square(),
                    cfg.huber_delta * (abs_err - 0.5 * cfg.huber_delta),
                )
                s_abs = (q_means.detach() - target_q_sample.unsqueeze(0)).abs()
                sample_huber = torch.where(
                    s_abs < cfg.huber_delta,
                    0.5 * s_abs.square(),
                    cfg.huber_delta * (s_abs - 0.5 * cfg.huber_delta),
                )
                std_term = (
                    q_stds
                    * (q_stds_det.square() - sample_huber)
                    / (q_stds_det + cfg.std_bias)
                )
                qf_loss = (ratios * (mean_huber + std_term)).mean(dim=1).sum()

            q_optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(qf_loss).backward()
                if cfg.max_grad_norm > 0.0:
                    scaler.unscale_(q_optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        qnet.parameters(), max_norm=cfg.max_grad_norm
                    )
                scaler.step(q_optimizer)
                scaler.update()
            else:
                qf_loss.backward()
                if cfg.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        qnet.parameters(), max_norm=cfg.max_grad_norm
                    )
                q_optimizer.step()
            return qf_loss.detach(), q_next.mean().detach()

        def _update_actor_and_alpha(
            data: dict[str, Any],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            obs_b = data["observations"]
            with autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_amp):
                pi, log_pi, _ = actor_fwd(obs_b)
                q_means, _ = qnet_stacked_fn(obs_b, pi)
                qf_val = (
                    torch.minimum(q_means[0], q_means[1])
                    if cfg.use_cdq
                    else 0.5 * (q_means[0] + q_means[1])
                )
                alpha_det = log_alpha.exp().detach()
                actor_loss = (alpha_det * log_pi.squeeze(-1) - qf_val).mean()
                alpha_loss = -log_alpha.exp() * (
                    log_pi.detach().mean() + target_entropy
                )
                joint_loss = actor_loss + alpha_loss

            policy_optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(joint_loss).backward(inputs=policy_params)
                if cfg.max_grad_norm > 0.0:
                    scaler.unscale_(policy_optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        actor_params, max_norm=cfg.max_grad_norm
                    )
                scaler.step(policy_optimizer)
                scaler.update()
            else:
                joint_loss.backward(inputs=policy_params)
                if cfg.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        actor_params, max_norm=cfg.max_grad_norm
                    )
                policy_optimizer.step()
            return actor_loss.detach(), log_alpha.exp().detach()

        obs = envs.reset()
        dones: torch.Tensor | None = None
        updates = 0
        last_qf_loss = torch.tensor(float("nan"), device=device)
        last_q_mean = torch.tensor(float("nan"), device=device)
        last_actor_loss = torch.tensor(float("nan"), device=device)
        last_alpha = log_alpha.exp().detach()
        learning_curve: list[dict[str, Any]] = []
        eval_wall_accum = 0.0

        t_start = time.perf_counter()
        min_ready_steps = max(cfg.learning_starts, num_steps)
        has_cpu_env = cfg.env_id in myosuite.gym_registry_specs()

        for global_step in range(1, cfg.max_global_steps + 1):
            with torch.no_grad():
                norm_obs = (
                    obs_normalizer(obs, update=True)
                    if obs_normalizer is not None
                    else obs
                )
                actions = actor.explore(obs=norm_obs, dones=dones, deterministic=False)
            next_obs, rewards, dones, infos = envs.step(actions)
            if reward_normalizer is not None:
                reward_normalizer.update_stats(rewards, dones)
            true_next_obs = torch.where(
                dones[:, None] > 0, infos["terminal_obs"], next_obs
            )
            rb.extend(
                {
                    "observations": obs,
                    "actions": actions,
                    "next": {
                        "observations": true_next_obs,
                        "rewards": rewards,
                        "truncations": infos["time_outs"],
                        "dones": dones,
                    },
                }
            )
            obs = next_obs

            if global_step >= min_ready_steps:
                for upd_idx in range(cfg.num_updates):
                    batch = rb.sample(batch_per_env)
                    if obs_normalizer is not None:
                        batch["observations"] = obs_normalizer(
                            batch["observations"], update=False
                        )
                        batch["next"]["observations"] = obs_normalizer(
                            batch["next"]["observations"], update=False
                        )
                    last_qf_loss, last_q_mean = _update_critic(batch)
                    run_policy = (
                        (upd_idx % cfg.policy_frequency == 0)
                        if cfg.num_updates > 1
                        else (global_step % cfg.policy_frequency == 0)
                    )
                    if run_policy:
                        last_actor_loss, last_alpha = _update_actor_and_alpha(batch)
                    with torch.no_grad():
                        torch._foreach_lerp_(tgt_params, src_params, cfg.tau)
                    updates += 1

            if cfg.log_every > 0 and global_step % cfg.log_every == 0:
                elapsed = time.perf_counter() - t_start
                sps = (global_step * cfg.num_envs) / max(elapsed, 1e-6)
                print(
                    f"[fastdsac] step={global_step}/{cfg.max_global_steps} "
                    f"env_steps={global_step * cfg.num_envs} updates={updates} "
                    f"sps={sps:.0f} rew={float(rewards.mean().item()):.3f} "
                    f"qf={float(last_qf_loss.item()):.3f} alpha={float(last_alpha.item()):.4f} "
                    f"wall={elapsed:.1f}s",
                    flush=True,
                )

            if (
                cfg.eval_every > 0
                and has_cpu_env
                and cfg.eval_episodes > 0
                and global_step % cfg.eval_every == 0
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_ev0 = time.perf_counter()
                train_elapsed = t_ev0 - t_start - eval_wall_accum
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
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                eval_wall_accum += time.perf_counter() - t_ev0
                learning_curve.append(
                    {
                        "global_step": global_step,
                        "env_steps": global_step * cfg.num_envs,
                        "train_wall_s": round(train_elapsed, 4),
                        **ev,
                    }
                )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_wall_s = time.perf_counter() - t_start - eval_wall_accum
        peak_torch_cuda_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            if device.type == "cuda"
            else 0.0
        )
        peak_rss_mb = _peak_rss_mb()

        ckpt_path = run_dir / "model_final.pt"
        cfg_dict = {
            **asdict(cfg),
            "run_dir": str(run_dir),
            "resolved_num_steps": num_steps,
            "resolved_gamma": gamma,
            "resolved_reward_scale": reward_scale,
            "resolved_actor_hidden_dim": actor_hidden_dim,
            "resolved_critic_hidden_dim": critic_hidden_dim,
            "resolved_alpha_init": alpha_init,
            "resolved_target_entropy_ratio": target_entropy_ratio,
            "resolved_log_std_min": log_std_min,
            "resolved_log_std_max": log_std_max,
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
                "reward_normalizer": (
                    reward_normalizer.state_dict()
                    if reward_normalizer is not None
                    else None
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
            from myosuite_fastdsac.onnx_export import export_fastdsac_onnx_bundle

            onnx_path = export_fastdsac_onnx_bundle(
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
                        f"CPU/mjlab contract mismatch on {cfg.env_id}: policy shapes "
                        f"({n_obs}, {n_act}) != CPU shapes ({cpu_obs_shape}, {cpu_act_shape})"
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


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Programmatic entry point returning the training summary dictionary."""
    cfg = tyro.cli(FastDSACConfig, args=argv)
    return train_fastdsac(cfg)


def cli(argv: list[str] | None = None) -> int:
    """Console-script entry point for ``myosuite-fastdsac`` (returns exit code ``0``)."""
    main(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
