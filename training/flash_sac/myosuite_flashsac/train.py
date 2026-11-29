# Copyright (c) 2026 Holiday Robotics (FlashSAC critic/actor/temperature update rules and
# warmup-cosine LR schedule adapted under MIT License; see training/flash_sac/LICENSE).
# Copyright (c) MyoSuite Authors (CLI, environment integration, evaluation, and ONNX export
# licensed under Apache-2.0).
"""FlashSAC off-policy trainer for MyoSuite CPU and ``mjlab`` environments."""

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
from myosuite_flashsac.buffer import RewardNormalizer, SimpleReplayBuffer
from myosuite_flashsac.env import FlashSACVecEnv, scale_unit_actions
from myosuite_flashsac.networks import (
    FlashSACActor,
    FlashSACDoubleCritic,
    FlashSACTemperature,
    ZetaNoiseSampler,
)
from myosuite_flashsac.presets import get_task_preset


def _peak_rss_mb() -> float | None:
    if resource is None:
        return None
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(rss / divisor, 2)


@dataclass
class FlashSACConfig:
    """Configuration for FlashSAC training on a registered MyoSuite environment."""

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
    num_updates: int = 1
    actor_update_period: int = 2
    num_steps: int | None = None
    gamma: float | None = None
    tau: float = 0.01
    learning_rate_init: float | None = None
    learning_rate_peak: float | None = None
    learning_rate_end: float = 1.5e-4
    learning_rate_warmup_rate: float = 1e-4
    learning_rate_decay_rate: float = 1.0
    actor_num_blocks: int | None = None
    actor_hidden_dim: int | None = None
    actor_bc_alpha: float = 0.0
    actor_noise_zeta_mu: float = 2.0
    actor_noise_zeta_max: int = 16
    critic_num_blocks: int | None = None
    critic_hidden_dim: int | None = None
    num_bins: int | None = None
    normalized_g_max: float | None = None
    normalize_reward: bool = True
    temp_initial_value: float = 0.01
    temp_target_sigma: float | None = None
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


def _select_min_q_log_probs(
    next_qs: torch.Tensor,
    next_q_log_probs: torch.Tensor,
) -> torch.Tensor:
    num_bins = next_q_log_probs.shape[-1]
    min_indices = next_qs.argmin(dim=0)
    return torch.gather(
        next_q_log_probs,
        dim=0,
        index=min_indices[None, :, None].expand(1, -1, num_bins),
    )[0]


def _compute_categorical_td_target(
    target_log_probs: torch.Tensor,
    reward: torch.Tensor,
    bootstrap: torch.Tensor,
    actor_entropy: torch.Tensor,
    discount: torch.Tensor,
    bin_values: torch.Tensor,
    min_v: float,
    max_v: float,
) -> torch.Tensor:
    num_bins = target_log_probs.shape[-1]
    batch_size = reward.shape[0]
    bin_width = (max_v - min_v) / (num_bins - 1)

    r_col = reward.reshape(-1, 1)
    boot_col = bootstrap.reshape(-1, 1)
    ent_col = actor_entropy.reshape(-1, 1)
    disc_col = discount.reshape(-1, 1)
    bins_row = bin_values.reshape(1, -1).to(target_log_probs.dtype)

    target_z = torch.clamp(
        r_col + disc_col * boot_col * (bins_row - ent_col), min_v, max_v
    )
    b = (target_z - min_v) / bin_width
    lower = torch.floor(b).long().clamp(0, num_bins - 1)
    upper = torch.clamp(lower + 1, 0, num_bins - 1)
    frac = b - lower.to(b.dtype)

    probs = target_log_probs.exp()
    m_l = probs * (1.0 - frac)
    m_u = probs * frac

    target_probs = torch.zeros(
        batch_size, num_bins, dtype=probs.dtype, device=probs.device
    )
    target_probs.scatter_add_(1, lower, m_l)
    target_probs.scatter_add_(1, upper, m_u)
    return target_probs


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
    actor: FlashSACActor,
    action_low: torch.Tensor,
    action_high: torch.Tensor,
    episodes: int,
    seed: int,
    device: torch.device,
    mimic_clips: int = 0,
) -> dict[str, Any]:
    """Evaluate deterministic FlashSAC actor via :func:`evaluate_policy_cpu`."""
    was_training = actor.training
    actor.eval()
    act_lo = action_low.to(device=device, dtype=torch.float32)
    act_hi = action_high.to(device=device, dtype=torch.float32)
    try:

        def _act_fn(obs_np: np.ndarray) -> np.ndarray:
            obs_t = torch.as_tensor(
                obs_np, dtype=torch.float32, device=device
            ).unsqueeze(0)
            unit = actor.deterministic_action(obs_t)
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
            "FlashSAC ONNX export (`export_onnx=True`) requires `onnx` and `onnxruntime`. "
            "Install `pip install -e '.[onnx]' onnx` or pass `--no-export-onnx`."
        )
    require_onnxruntime()


def train_flashsac(cfg: FlashSACConfig) -> dict[str, Any]:
    """Run FlashSAC training and save native ``.pt`` (and optional ``.onnx``) artifacts."""
    preset = get_task_preset(cfg.env_id)
    num_steps = cfg.num_steps if cfg.num_steps is not None else preset.num_steps
    gamma = cfg.gamma if cfg.gamma is not None else preset.gamma
    num_bins = cfg.num_bins if cfg.num_bins is not None else preset.num_bins
    g_max = (
        cfg.normalized_g_max
        if cfg.normalized_g_max is not None
        else preset.normalized_g_max
    )
    min_v, max_v = -float(g_max), float(g_max)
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
    actor_num_blocks = (
        cfg.actor_num_blocks
        if cfg.actor_num_blocks is not None
        else preset.actor_num_blocks
    )
    critic_num_blocks = (
        cfg.critic_num_blocks
        if cfg.critic_num_blocks is not None
        else preset.critic_num_blocks
    )
    target_sigma = (
        cfg.temp_target_sigma
        if cfg.temp_target_sigma is not None
        else preset.temp_target_sigma
    )
    lr_init = (
        cfg.learning_rate_init
        if cfg.learning_rate_init is not None
        else preset.learning_rate
    )
    lr_peak = (
        cfg.learning_rate_peak
        if cfg.learning_rate_peak is not None
        else preset.learning_rate
    )

    run_dir = (
        Path(cfg.run_dir)
        if cfg.run_dir is not None
        else Path("logs/flashsac") / f"{cfg.env_id}_{cfg.backend}_s{cfg.seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if cfg.export_onnx:
        _check_onnx_export_deps()
    device = _resolve_device(cfg.device, cfg.backend)
    prev_threads = torch.get_num_threads()
    if device.type == "cpu" and prev_threads > 8:
        torch.set_num_threads(8)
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

    envs = FlashSACVecEnv(
        cfg.env_id,
        backend=cfg.backend,
        num_envs=cfg.num_envs,
        device=device,
        seed=cfg.seed,
        cpu_vec_mode=cfg.cpu_vec_mode,
    )
    try:
        n_obs, n_act = envs.num_obs, envs.num_actions
        target_entropy = (
            0.5 * n_act * math.log(2.0 * math.pi * math.e * target_sigma**2)
        )

        actor = FlashSACActor(
            input_dim=n_obs,
            action_dim=n_act,
            hidden_dim=actor_hidden_dim,
            num_blocks=actor_num_blocks,
            device=device,
        )
        critic = FlashSACDoubleCritic(
            obs_dim=n_obs,
            action_dim=n_act,
            hidden_dim=critic_hidden_dim,
            num_blocks=critic_num_blocks,
            num_bins=num_bins,
            min_v=min_v,
            max_v=max_v,
            device=device,
        )
        target_critic = copy.deepcopy(critic)
        target_critic.load_state_dict(critic.state_dict())
        temperature = FlashSACTemperature(
            initial_value=cfg.temp_initial_value, device=device
        )
        noise_sampler = ZetaNoiseSampler(
            num_envs=cfg.num_envs,
            action_dim=n_act,
            zeta_mu=cfg.actor_noise_zeta_mu,
            zeta_max=cfg.actor_noise_zeta_max,
            device=device,
        )
        reward_normalizer = (
            RewardNormalizer(
                num_envs=cfg.num_envs, gamma=gamma, g_max=g_max, device=device
            )
            if cfg.normalize_reward
            else None
        )

        total_updates = max(1, cfg.max_global_steps * cfg.num_updates)
        warmup_steps = max(0, int(cfg.learning_rate_warmup_rate * total_updates))
        decay_steps = max(
            warmup_steps + 1, int(cfg.learning_rate_decay_rate * total_updates)
        )

        def _scheduled_lr(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return lr_init + (lr_peak - lr_init) * (step / warmup_steps)
            if step < decay_steps:
                prog = (step - warmup_steps) / max(1, decay_steps - warmup_steps)
                return cfg.learning_rate_end + (
                    lr_peak - cfg.learning_rate_end
                ) * 0.5 * (1.0 + math.cos(math.pi * prog))
            return cfg.learning_rate_end

        use_fused = device.type == "cuda" and torch.cuda.is_available()
        use_foreach = not use_fused
        actor_params = list(actor.parameters())
        temp_params = list(temperature.parameters())
        policy_opt = optim.Adam(
            [
                {"params": actor_params, "lr": lr_init},
                {"params": temp_params, "lr": lr_init},
            ],
            lr=lr_init,
            fused=use_fused,
            foreach=use_foreach,
        )
        critic_opt = optim.Adam(
            critic.parameters(),
            lr=lr_init,
            fused=use_fused,
            foreach=use_foreach,
        )
        actor_step_count = 0
        critic_step_count = 0

        src_params = list(critic.parameters())
        tgt_params = list(target_critic.parameters())
        src_buffers = [
            critic.embedder.norm.running_mean,
            critic.embedder.norm.running_var,
            *(b.norm1.running_mean for b in critic.encoder),
            *(b.norm1.running_var for b in critic.encoder),
            *(b.norm2.running_mean for b in critic.encoder),
            *(b.norm2.running_var for b in critic.encoder),
        ]
        tgt_buffers = [
            target_critic.embedder.norm.running_mean,
            target_critic.embedder.norm.running_var,
            *(b.norm1.running_mean for b in target_critic.encoder),
            *(b.norm1.running_var for b in target_critic.encoder),
            *(b.norm2.running_mean for b in target_critic.encoder),
            *(b.norm2.running_var for b in target_critic.encoder),
        ]
        bin_values_1d = critic.predictor.bin_values.reshape(-1)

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
        critic_fwd = torch.compile(critic) if cfg.compile else critic
        target_critic_fwd = (
            torch.compile(target_critic) if cfg.compile else target_critic
        )

        amp_dev = "cuda" if device.type == "cuda" else "cpu"

        def _step_actor_and_temp(
            batch: dict[str, Any],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal actor_step_count
            obs_b = batch["observations"]
            lr_now = _scheduled_lr(critic_step_count)
            for pg in policy_opt.param_groups:
                pg["lr"] = lr_now
            actor_step_count += 1

            with autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_amp):
                actions_cur, log_probs_cur = actor_fwd(obs_b, training=True)
                qs, _ = critic_fwd(obs_b, actions_cur, training=False)
                q_min = torch.minimum(qs[0], qs[1])

                temp_val = temperature().detach()
                actor_loss = (log_probs_cur * temp_val - q_min).mean()
                if cfg.actor_bc_alpha > 0.0:
                    q_abs = torch.abs(q_min).mean().detach()
                    bc_loss = ((actions_cur - batch["actions"]) ** 2).mean()
                    actor_loss = actor_loss + cfg.actor_bc_alpha * q_abs * bc_loss
                entropy = -log_probs_cur.mean()
                temp_cur = temperature()
                temp_loss = temp_cur * (entropy.detach() - target_entropy)
                joint_loss = actor_loss + temp_loss

            policy_opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(joint_loss).backward(inputs=actor_params + temp_params)
                scaler.step(policy_opt)
                scaler.update()
            else:
                joint_loss.backward(inputs=actor_params + temp_params)
                policy_opt.step()
            actor.normalize_parameters()
            return actor_loss.detach(), temp_cur.detach()

        def _step_critic(batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal critic_step_count
            obs_b = batch["observations"]
            next_obs_b = batch["next"]["observations"]
            act_b = batch["actions"]
            rewards_b = batch["next"]["rewards"]
            if reward_normalizer is not None:
                rewards_b = reward_normalizer.scale(rewards_b)
            dones_b = batch["next"]["dones"].bool()
            trunc_b = batch["next"]["truncations"].bool()
            bootstrap = (trunc_b | ~dones_b).float()
            discount = gamma ** batch["next"]["effective_n_steps"]

            lr_now = _scheduled_lr(critic_step_count)
            critic_opt.param_groups[0]["lr"] = lr_now
            critic_step_count += 1

            with autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    next_actions, next_log_probs = actor_fwd(next_obs_b, training=False)
                    temp_val = temperature()
                    next_actor_ent = temp_val * next_log_probs
                    next_qs, next_q_logp = target_critic_fwd(
                        next_obs_b, next_actions, training=False
                    )
                    sel_logp = _select_min_q_log_probs(next_qs, next_q_logp)
                    target_probs = _compute_categorical_td_target(
                        target_log_probs=sel_logp,
                        reward=rewards_b,
                        bootstrap=bootstrap,
                        actor_entropy=next_actor_ent,
                        discount=discount,
                        bin_values=bin_values_1d,
                        min_v=min_v,
                        max_v=max_v,
                    )
                    q_mean = next_qs.mean()

                _, pred_logp = critic_fwd(obs_b, act_b, training=True)
                ce_loss = -(target_probs.unsqueeze(0) * pred_logp).sum(dim=-1)
                critic_loss = ce_loss.mean()

            critic_opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(critic_loss).backward()
                scaler.step(critic_opt)
                scaler.update()
            else:
                critic_loss.backward()
                critic_opt.step()
            critic.normalize_parameters()

            with torch.no_grad():
                torch._foreach_lerp_(tgt_params, src_params, cfg.tau)
                torch._foreach_copy_(tgt_buffers, src_buffers)
            return critic_loss.detach(), q_mean.detach()

        obs = envs.reset()
        dones: torch.Tensor | None = None
        updates = 0
        last_qf_loss = torch.tensor(float("nan"), device=device)
        last_q_mean = torch.tensor(float("nan"), device=device)
        last_actor_loss = torch.tensor(float("nan"), device=device)
        last_temp = temperature().detach()
        learning_curve: list[dict[str, Any]] = []
        eval_wall_accum = 0.0

        t_start = time.perf_counter()
        min_ready_steps = max(cfg.learning_starts, num_steps)
        has_cpu_env = cfg.env_id in myosuite.gym_registry_specs()

        for global_step in range(1, cfg.max_global_steps + 1):
            actions = noise_sampler.sample(actor, obs, dones=dones, deterministic=False)
            next_obs, rewards, dones, infos = envs.step(actions)
            if reward_normalizer is not None:
                reward_normalizer.update(rewards, dones)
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
                for _ in range(cfg.num_updates):
                    batch = rb.sample(batch_per_env)
                    if updates % cfg.actor_update_period == 0:
                        last_actor_loss, last_temp = _step_actor_and_temp(batch)
                    last_qf_loss, last_q_mean = _step_critic(batch)
                    updates += 1

            if cfg.log_every > 0 and global_step % cfg.log_every == 0:
                elapsed = time.perf_counter() - t_start
                sps = (global_step * cfg.num_envs) / max(elapsed, 1e-6)
                print(
                    f"[flashsac] step={global_step}/{cfg.max_global_steps} "
                    f"env_steps={global_step * cfg.num_envs} updates={updates} "
                    f"sps={sps:.0f} rew={float(rewards.mean().item()):.3f} "
                    f"qf={float(last_qf_loss.item()):.3f} temp={float(last_temp.item()):.4f} "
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
            "resolved_num_bins": num_bins,
            "resolved_normalized_g_max": g_max,
            "resolved_actor_hidden_dim": actor_hidden_dim,
            "resolved_critic_hidden_dim": critic_hidden_dim,
            "resolved_actor_num_blocks": actor_num_blocks,
            "resolved_critic_num_blocks": critic_num_blocks,
            "resolved_temp_target_sigma": target_sigma,
            "resolved_learning_rate_init": lr_init,
            "resolved_learning_rate_peak": lr_peak,
            "effective_batch_size": effective_batch_size,
        }
        torch.save(
            {
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "target_critic": target_critic.state_dict(),
                "temperature": temperature.state_dict(),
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
            from myosuite_flashsac.onnx_export import export_flashsac_onnx_bundle

            onnx_path = export_flashsac_onnx_bundle(
                actor=actor,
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
            "last_temperature": float(last_temp.item()),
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
        if device.type == "cpu" and torch.get_num_threads() != prev_threads:
            torch.set_num_threads(prev_threads)
        envs.close()


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Programmatic entry point returning the training summary dictionary."""
    cfg = tyro.cli(FlashSACConfig, args=argv)
    return train_flashsac(cfg)


def cli(argv: list[str] | None = None) -> int:
    """Console-script entry point for ``myosuite-flashsac`` (returns exit code ``0``)."""
    main(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
