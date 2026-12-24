# Continuous Gaussian distributional Huber critic updates and DEM regularization adapted
# from FastDSAC (see training/sac/LICENSE); MyoSuite trainer and CLI by MyoSuite Authors
# (Apache-2.0). The vector env, replay buffer, evaluation and ONNX export come from
# training/common (myosuite-training).
"""Canonical Soft Actor-Critic (SAC) trainer for MyoSuite CPU and ``mjlab`` environments."""

from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.amp import GradScaler, autocast

from myosuite_sac.networks import GaussianDistCritic, SACActor, ZetaNoiseSampler
from myosuite_training.adapters import VecEnvAdapter, resolve_device, scale_unit_actions
from myosuite_training.overlap import OverlappedUpdates
from myosuite_training.training_state import (
    load_training_state,
    optimizer_step,
    resume_settings,
    save_training_state,
)
from myosuite_training.artifacts import (
    DeterministicPolicy,
    check_onnx_export_deps,
    export_onnx_bundle,
    require_myosuite_apis,
    write_run_manifests,
)
from myosuite_training.benchmark import claim_summary, peak_rss_mb
from myosuite_training.buffer import EmpiricalNormalization, SimpleReplayBuffer
from myosuite_training.evaluation import evaluate_policy_cpu, has_cpu_registration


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
    overlap: bool = True
    """Step the environments while the updates run in a second thread, on a second CUDA stream
    (on by default; CUDA only, other devices step and update in turn). The updates then sample the buffer as it was before the step, so a transition
    is first used one step later, and draw from their own seeded generator."""
    obs_store_dtype: Literal["float32", "float16"] = "float32"
    eval_episodes: int = 4
    eval_every: int = 0
    eval_mimic_clips: int = 10  # -1 evaluates all clips in the motion library
    log_every: int = 100
    export_onnx: bool = True
    max_grad_norm: float = 0.0
    """Clip the critic and actor gradient norms to this value (``0``: off)."""
    max_wall_minutes: float = 0.0
    """Stop training after this wall time, counted from the start of the call, then evaluate
    and export as usual (``0``: off)."""
    checkpoint_every: int = 0
    """Write ``training_state.pt`` every this many vector steps (it is always written at the end)."""
    resume: Path | None = None
    """``training_state.pt`` (or its run folder) to continue from. ``max_global_steps`` stays
    the total budget. The replay buffer is not saved and refills over ``learning_starts`` steps."""


class DeterministicActor(nn.Module):
    """Exposes :meth:`SACActor.deterministic_action` as ``forward`` for ONNX export."""

    def __init__(self, actor: SACActor) -> None:
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Map normalized observations to deterministic ``[-1, 1]`` actions."""
        return self.actor.deterministic_action(obs)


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
    task_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the deterministic SAC actor with :func:`myosuite_training.evaluation.evaluate_policy_cpu`."""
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
            task_kwargs=task_kwargs,
        )
    finally:
        if was_training:
            actor.train()


def use_overlap(cfg: SACConfig, device: torch.device) -> bool:
    """Whether the updates run while the environments step (``cfg.overlap``, CUDA only).

    Raises:
        ValueError: If overlap would run with ``learning_starts < 1``.
    """
    if not cfg.overlap or device.type != "cuda":
        return False
    if cfg.learning_starts < 1:
        raise ValueError("overlap needs learning_starts >= 1 (or --no-overlap)")
    return True


def train_sac(cfg: SACConfig) -> dict[str, Any]:
    """Run SAC training and save native ``.pt`` (and optional ``.onnx``) artifacts."""
    t_start = time.perf_counter()
    max_tanh_sigma = 2.0 / math.sqrt(2.0 * math.pi * math.e)
    if cfg.target_sigma is not None and not (
        0.0 < float(cfg.target_sigma) < max_tanh_sigma
    ):
        raise ValueError(
            f"Expected 0 < target_sigma < {max_tanh_sigma:.5f} (pre-tanh Gaussian target within tanh max entropy ln 2), got {cfg.target_sigma}"
        )
    if cfg.max_grad_norm < 0.0:
        raise ValueError(f"Expected max_grad_norm >= 0, got {cfg.max_grad_norm}")
    if cfg.num_envs < 1:
        raise ValueError(f"Expected num_envs >= 1, got {cfg.num_envs}")
    if cfg.num_steps < 1:
        raise ValueError(f"Expected num_steps >= 1, got {cfg.num_steps}")
    if cfg.policy_frequency < 1:
        raise ValueError(f"Expected policy_frequency >= 1, got {cfg.policy_frequency}")
    if not (0.0 < cfg.lr_end_factor <= 1.0):
        raise ValueError(f"Expected 0 < lr_end_factor <= 1.0, got {cfg.lr_end_factor}")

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

    run_dir = (
        Path(cfg.run_dir)
        if cfg.run_dir is not None
        else Path("logs/sac") / f"{cfg.env_id}_{cfg.backend}_s{cfg.seed}"
    )
    require_myosuite_apis()
    run_dir.mkdir(parents=True, exist_ok=True)
    claim_summary(run_dir, "sac", remove=False)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if cfg.export_onnx:
        check_onnx_export_deps("pip install 'myosuite-sac[onnx]'")
    device = resolve_device(cfg.device, cfg.backend)
    overlapped = use_overlap(cfg, device)
    if device.type == "cuda":
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    batch_per_env = max(1, resolved_batch_size // cfg.num_envs)
    effective_batch_size = batch_per_env * cfg.num_envs
    use_amp = bool(cfg.amp and device.type == "cuda" and effective_batch_size >= 512)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    scaler = GradScaler(
        device=device.type if device.type == "cuda" else "cpu",
        enabled=(use_amp and amp_dtype == torch.float16),
    )

    overlap: OverlappedUpdates | None = None
    envs = VecEnvAdapter(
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
                # Overlapped updates pass their noise in.
                _w_noise = (_w_obs.new_zeros(len(_w_obs), n_act),) if overlapped else ()
                _w_act, _w_lp = actor_fwd(_w_obs, *_w_noise)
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

        # With overlap the updates draw from their own random state, the step from the global one.
        if overlapped:
            overlap = OverlappedUpdates(device, cfg.seed)
        update_rng = overlap.generator if overlap is not None else None

        def _randn_like(x: torch.Tensor) -> torch.Tensor:
            if update_rng is None:
                return torch.randn_like(x)
            return torch.randn(
                x.shape, dtype=x.dtype, device=x.device, generator=update_rng
            )

        def _sample_policy(o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if update_rng is None:
                return actor_fwd(o)
            noise = torch.randn(
                (*o.shape[:-1], n_act), device=o.device, generator=update_rng
            )
            return actor_fwd(o, noise)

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

                    next_act, next_log_pi = _sample_policy(next_obs_b)
                    next_means, next_stds = qnet_tgt_stacked_fn(next_obs_b, next_act)
                    z = _randn_like(next_means).clamp(-3.0, 3.0)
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

            optimizer_step(
                q_optimizer,
                qf_loss,
                scaler=scaler,
                max_grad_norm=cfg.max_grad_norm,
            )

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
                pi_act, log_pi = _sample_policy(obs_b)
                q_means, _ = qnet_stacked_fn(obs_b, pi_act)
                q_min = torch.minimum(q_means[0], q_means[1])
                alpha_detached = log_alpha.exp().detach()
                actor_loss = (alpha_detached * log_pi - q_min).mean()
                alpha_loss = -(
                    log_alpha.exp() * (log_pi.detach() + target_entropy)
                ).mean()
                joint_loss = actor_loss + alpha_loss

            optimizer_step(
                policy_optimizer,
                joint_loss,
                scaler=scaler,
                max_grad_norm=cfg.max_grad_norm,
                clip_params=actor_params,
                inputs=[*actor_params, log_alpha],
            )
            with torch.no_grad():
                log_alpha.clamp_(min=-20.0, max=5.0)
            return actor_loss.detach(), log_alpha.exp().detach()

        run_id = resume_settings("sac", cfg)
        if cfg.lr_end_factor < 1.0:  # the decay is laid out over the whole budget
            run_id["max_global_steps"] = cfg.max_global_steps
        components: dict[str, Any] = {
            "actor": actor,
            "qnet": qnet,
            "qnet_target": qnet_target,
            "policy_optimizer": policy_optimizer,
            "q_optimizer": q_optimizer,
            "log_alpha": log_alpha,
            "mean_std": mean_std,
            "mean_std_init": mean_std_init,
            "noise_sampler": noise_sampler,
        }
        if scaler.is_enabled():
            components["scaler"] = scaler
        if obs_normalizer is not None:
            components["obs_normalizer"] = obs_normalizer
        generators = {} if overlap is None else {"update": overlap.generator}
        updates = 0
        start_step = 0
        train_wall_s = 0.0
        learning_curve: list[dict[str, Any]] = []
        if cfg.resume is not None:
            counters = load_training_state(
                cfg.resume, run=run_id, components=components, generators=generators
            )
            start_step = counters["global_step"]
            updates = counters["updates"]
            critic_step = counters["critic_step"]
            train_wall_s = counters["train_wall_s"]
            learning_curve = counters["learning_curve"]
        # A rejected request keeps the previous result; a crash from here on leaves none.
        claim_summary(run_dir, "sac")
        start_updates = updates
        step_num = start_step

        # Resumed runs draw new starts, away from the evaluation seeds.
        reset_offset = 1_000_000 + start_step if start_step > 0 else 0
        obs = envs.reset(seed=cfg.seed + reset_offset)
        dones: torch.Tensor | None = None
        last_qf_loss = torch.zeros((), device=device)
        last_q_mean = torch.zeros((), device=device)
        last_actor_loss = torch.zeros((), device=device)
        last_alpha = log_alpha.exp().detach().squeeze(0)
        has_cpu_env = has_cpu_registration(cfg.env_id)

        def run_updates() -> None:
            nonlocal updates, last_qf_loss, last_q_mean, last_actor_loss, last_alpha
            for _upd_idx in range(resolved_num_updates):
                raw_batch = rb.sample(batch_per_env, generator=update_rng)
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

        def save_state(wall_s: float) -> None:
            save_training_state(
                run_dir / "training_state.pt",
                run=run_id,
                components=components,
                generators=generators,
                counters={
                    "global_step": step_num,
                    "updates": updates,
                    "critic_step": critic_step,
                    "train_wall_s": wall_s,
                    "learning_curve": learning_curve,
                },
            )

        t_seg = time.perf_counter()
        stopped_by_wall = False

        for global_step in range(start_step, cfg.max_global_steps):
            if (
                cfg.max_wall_minutes > 0.0
                and global_step > start_step
                and time.perf_counter() - t_start >= 60.0 * cfg.max_wall_minutes
            ):
                stopped_by_wall = True
                break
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

            # A resumed run refills its empty buffer before the first update.
            learn = global_step >= start_step + cfg.learning_starts
            if learn and overlap is not None:
                # The step writes nothing the updates read: the normalizer statistics and the
                # transition are stored after both. The first updates (compilation) run alone.
                first = updates - start_updates < cfg.policy_frequency
                overlap.start(run_updates, alone=first)
            next_obs, rewards, next_dones, infos = envs.step(actions)
            if overlap is not None:
                overlap.wait()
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

            if learn and overlap is None:
                run_updates()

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
                and (step_num % cfg.eval_every == 0 or step_num == cfg.max_global_steps)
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
                    task_kwargs=envs.task_kwargs,
                )
                learning_curve.append(
                    {
                        "global_step": step_num,
                        "env_steps": step_num * cfg.num_envs,
                        "train_wall_s": round(train_wall_s, 4),
                        **ev,
                    }
                )
                t_seg = time.perf_counter()

            if cfg.checkpoint_every > 0 and step_num % cfg.checkpoint_every == 0:
                save_state(train_wall_s + time.perf_counter() - t_seg)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - t_seg
        peak_torch_cuda_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
            if device.type == "cuda"
            else 0.0
        )
        peak_rss = peak_rss_mb()

        save_state(train_wall_s)
        ckpt_path = run_dir / "model_final.pt"
        cfg_dict = {
            **asdict(cfg),
            "run_dir": str(run_dir),
            "resume": None if cfg.resume is None else str(cfg.resume),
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
                "global_step": step_num,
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
            onnx_path = export_onnx_bundle(
                policy=DeterministicPolicy(
                    DeterministicActor(actor),
                    obs_normalizer,
                    envs.action_low,
                    envs.action_high,
                ),
                obs_dim=n_obs,
                act_dim=n_act,
                checkpoint_path=ckpt_path,
                output_path=onnx_target,
                framework="sac",
                task_id=cfg.env_id,
                global_step=step_num,
            )
        else:
            onnx_target.unlink(missing_ok=True)
            Path(f"{onnx_target}.manifest.json").unlink(missing_ok=True)

        total_env_steps = step_num * cfg.num_envs
        summary: dict[str, Any] = {
            "method": "sac",
            "env_id": cfg.env_id,
            "backend": cfg.backend,
            "seed": cfg.seed,
            "num_envs": cfg.num_envs,
            "global_steps": step_num,
            "stopped_by_wall": stopped_by_wall,
            "env_steps": total_env_steps,
            "updates": updates,
            "train_wall_s": train_wall_s,
            "steps_per_sec": total_env_steps / max(train_wall_s, 1e-8),
            "overlap": overlapped,
            "peak_torch_cuda_mb": peak_torch_cuda_mb,
            "peak_rss_mb": peak_rss,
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

        eval_solved: float | None = None
        if cfg.eval_episodes > 0 and has_cpu_env:
            mimic_c = cfg.eval_mimic_clips if cfg.env_id == "myoMimic-v0" else 0
            has_point = bool(learning_curve) and (
                learning_curve[-1]["global_step"] == step_num
            )
            # A point restored by --resume may have used another eval_episodes.
            if has_point and step_num > start_step:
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
                        task_kwargs=envs.task_kwargs,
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
                    task_kwargs=envs.task_kwargs,
                )
                if has_point:
                    learning_curve.pop()
                learning_curve.append(
                    {
                        "global_step": step_num,
                        "env_steps": total_env_steps,
                        "train_wall_s": round(train_wall_s, 4),
                        **{k: v for k, v in ev_final.items() if k != "mimic_eval"},
                    }
                )
            save_state(train_wall_s)  # now with the final curve point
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
        manifest_path = write_run_manifests(
            run_dir,
            cfg.env_id,
            obs_dim=n_obs,
            act_dim=n_act,
            env_steps=total_env_steps,
            success_pct=success_pct,
            onnx_path=onnx_path,
            has_cpu_env=has_cpu_env,
            step_dt=envs.step_dt,
            task_kwargs=envs.task_kwargs,
        )
        summary["manifest"] = str(manifest_path)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        if overlap is not None:
            overlap.close()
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
