# Copyright (c) 2025 Younggyo Seo (critic and actor update equations adapted under the
# MIT License from https://github.com/younggyoseo/FastTD3 fast_td3/train.py; see
# training/td3/LICENSE).
# Copyright (c) MyoSuite Authors (trainer wiring, CLI and evaluation; Apache-2.0).
"""Canonical TD3 trainer (FastTD3 variant) for MyoSuite CPU and ``mjlab`` environments."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.amp import GradScaler, autocast

from myosuite_td3.graphs import UpdateGraphs
from myosuite_td3.mirror import MirrorMap, mirror_batch
from myosuite_td3.networks import Actor, Critic, SymmetricActor
from myosuite_td3.reward import RewardNormalizer
from myosuite_training.adapters import VecEnvAdapter, resolve_device, scale_unit_actions
from myosuite_training.artifacts import (
    DeterministicPolicy,
    require_myosuite_apis,
    check_onnx_export_deps,
    export_onnx_bundle,
    write_run_manifests,
)
from myosuite_training.benchmark import claim_summary, peak_rss_mb
from myosuite_training.buffer import EmpiricalNormalization, SimpleReplayBuffer
from myosuite_training.evaluation import evaluate_policy_cpu, has_cpu_registration
from myosuite_training.overlap import OverlappedUpdates
from myosuite_training.training_state import (
    load_training_state,
    optimizer_step,
    resume_settings,
    save_training_state,
)


@dataclass
class TD3Config:
    """Configuration of a TD3 run on a registered MyoSuite environment.

    ``None`` sizes and
    ``gamma`` resolve from the action dimension (``<= 16`` actuators: smaller networks,
    ``gamma = 0.97``), never from the ``env_id``.
    """

    env_id: str = "myoElbowPose1D6MRandom-v0"
    backend: Literal["cpu", "mjlab"] = "cpu"
    cpu_vec_mode: Literal["sync", "async"] = "sync"
    run_dir: Path | None = None
    seed: int = 1
    device: str = "auto"
    num_envs: int = 4
    max_global_steps: int = 5_000
    """Vector steps; the environment-step budget is ``max_global_steps * num_envs``."""
    buffer_size: int = 4_096
    """Transitions stored per parallel environment."""
    batch_size: int = 256
    learning_starts: int = 16
    """Vector steps of uniform random actions before learning starts."""
    num_updates: int = 2
    """Critic updates per vector step."""
    policy_frequency: int = 2
    """Delayed policy update: one actor update every this many critic updates."""
    num_steps: int = 3
    """Horizon of the n-step return targets."""
    gamma: float | None = None
    tau: float = 0.1
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    weight_decay: float = 0.1
    actor_hidden_dim: int | None = None
    critic_hidden_dim: int | None = None
    init_scale: float = 0.01
    policy_noise: float = 0.001
    """Std of the target policy smoothing noise."""
    noise_clip: float = 0.5
    std_min: float = 0.001
    """Lowest per-environment exploration noise scale."""
    std_max: float = 0.4
    """Highest per-environment exploration noise scale."""
    num_atoms: int = 101
    v_min: float = -10.0
    v_max: float = 10.0
    reward_normalization: bool = True
    """Scale rewards by the running return statistics so returns fit ``[v_min, v_max]`` (heuristic)."""
    use_cdq: bool = True
    """Clipped double Q: use the smaller of the two critics."""
    obs_normalization: bool = True
    amp: bool = True
    """Mixed precision on CUDA for effective batches of at least 512."""
    amp_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    compile: bool = False
    """Compile the critic and actor losses with ``torch.compile``: faster updates after a
    start-up cost, so it pays off for long GPU runs with large batches."""
    overlap: bool = True
    """Step the environments while the updates run in a second thread, on a second CUDA stream
    (on by default; CUDA only, other devices step and update in turn).
    The updates then sample the buffer as it was before the step, so a transition is first used
    one step later."""
    cuda_graph: bool = False
    """Capture the update step as a CUDA graph (CUDA only, ``amp_dtype`` ``bfloat16``): the same kernels,
    launched once instead of one by one. It changes the speed only."""
    mirror_map: Path | None = None
    """``.npz`` with ``obs_index``, ``obs_sign`` and ``act_index`` (see ``myosuite_td3.mirror``) of the
    environment's left-right reflection. With it, the actor is mirror symmetric and the updates
    also train on the mirrored transitions (half of each batch is sampled, half is its mirror)."""
    mirror_actor: bool = True
    """With ``mirror_map``: make the actor exactly mirror equivariant."""
    mirror_replay: bool = True
    """With ``mirror_map``: add the mirror image of every sampled batch."""
    obs_store_dtype: Literal["float32", "float16"] = "float32"
    eval_episodes: int = 4
    eval_every: int = 0
    """Learning-curve evaluation period in vector steps (``0``: final evaluation only)."""
    eval_mimic_clips: int = 10
    """Clips of the final ``myoMimic-v0`` tracking evaluation (``-1``: all)."""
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


def _validate(cfg: TD3Config) -> None:
    checks = {
        "num_envs >= 1": cfg.num_envs >= 1,
        "num_steps >= 1": cfg.num_steps >= 1,
        "num_updates >= 1": cfg.num_updates >= 1,
        "policy_frequency >= 1": cfg.policy_frequency >= 1,
        "0 < tau <= 1": 0.0 < cfg.tau <= 1.0,
        "num_atoms >= 2": cfg.num_atoms >= 2,
        "v_min < 0 < v_max": cfg.v_min < 0.0 < cfg.v_max,
        "max_grad_norm >= 0": cfg.max_grad_norm >= 0.0,
        "0 <= std_min <= std_max": 0.0 <= cfg.std_min <= cfg.std_max,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Invalid TD3Config: expected {', '.join(failed)}")


@torch.no_grad()
def evaluate_actor(
    *,
    env_id: str,
    actor: Actor,
    obs_normalizer: EmpiricalNormalization | None,
    action_low: torch.Tensor,
    action_high: torch.Tensor,
    episodes: int,
    seed: int,
    device: torch.device,
    mimic_clips: int = 0,
    task_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score the deterministic actor with :func:`myosuite_training.evaluation.evaluate_policy_cpu`.

    Args:
        env_id: Registered CPU environment id.
        actor: Actor to evaluate.
        obs_normalizer: Training observation normalizer, used frozen.
        action_low: Lower action bounds.
        action_high: Upper action bounds.
        episodes: Evaluation episodes.
        seed: Training seed.
        device: Device of the actor.
        mimic_clips: Clips of the ``myoMimic-v0`` tracking evaluation (``0``: skip).
        task_kwargs: Task arguments of the training environments.

    Returns:
        The evaluation metrics.
    """
    was_training = actor.training
    actor.eval()
    act_lo = action_low.to(device=device, dtype=torch.float32)
    act_hi = action_high.to(device=device, dtype=torch.float32)

    def _act_fn(obs_np: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        if obs_normalizer is not None:
            obs_t = obs_normalizer(obs_t, update=False)
        return scale_unit_actions(actor(obs_t), act_lo, act_hi)[0].cpu().numpy()

    try:
        return evaluate_policy_cpu(
            env_id,
            _act_fn,
            episodes=episodes,
            seed=seed,
            mimic_clips=mimic_clips,
            task_kwargs=task_kwargs,
        )
    finally:
        if was_training:
            actor.train()


def use_cuda_graph(cfg: TD3Config, device: torch.device) -> bool:
    """Whether the update step runs as a CUDA graph (``cfg.cuda_graph``).

    Raises:
        ValueError: If the graph is requested without CUDA, with float16 scaling or with ``compile``.
    """
    if not cfg.cuda_graph:
        return False
    if device.type != "cuda":
        raise ValueError("cuda_graph needs a CUDA device")
    if cfg.compile or (cfg.amp and cfg.amp_dtype == "float16"):
        raise ValueError(
            "cuda_graph needs amp_dtype bfloat16 (or --no-amp) and no --compile"
        )
    return True


def use_overlap(cfg: TD3Config, device: torch.device) -> bool:
    """Whether the updates run while the environments step (``cfg.overlap``, CUDA only).

    Raises:
        ValueError: If overlap would run with ``learning_starts < 1``.
    """
    if not cfg.overlap or device.type != "cuda":
        return False
    if cfg.learning_starts < 1:
        raise ValueError("overlap needs learning_starts >= 1 (or --no-overlap)")
    return True


def train_td3(cfg: TD3Config) -> dict[str, Any]:
    """Train TD3 and write ``model_final.pt``, ``summary.json``, manifests and an ONNX bundle.

    Args:
        cfg: Run configuration.

    Returns:
        The run summary also written to ``<run_dir>/summary.json``.
    """
    t_start = time.perf_counter()
    _validate(cfg)
    require_myosuite_apis()
    run_dir = (
        Path(cfg.run_dir)
        if cfg.run_dir is not None
        else Path("logs/td3") / f"{cfg.env_id}_{cfg.backend}_s{cfg.seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    claim_summary(run_dir, "td3", remove=False)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if cfg.export_onnx:
        check_onnx_export_deps("pip install 'myosuite-td3[onnx]'")
    device = resolve_device(cfg.device, cfg.backend)
    overlapped = use_overlap(cfg, device)
    if device.type == "cuda":
        torch.empty(0, device=device)  # initialise the CUDA context first
        torch.cuda.reset_peak_memory_stats(device)

    mirror = MirrorMap.load(cfg.mirror_map) if cfg.mirror_map is not None else None
    mirror_replay = mirror is not None and cfg.mirror_replay
    batch_per_env = max(
        1, cfg.batch_size // cfg.num_envs // (2 if mirror_replay else 1)
    )
    effective_batch_size = batch_per_env * cfg.num_envs * (2 if mirror_replay else 1)
    use_amp = bool(cfg.amp and device.type == "cuda" and effective_batch_size >= 512)
    use_graph = use_cuda_graph(cfg, device)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    amp_dev = "cuda" if device.type == "cuda" else "cpu"
    scaler = GradScaler(amp_dev, enabled=use_amp and amp_dtype == torch.float16)

    overlap: OverlappedUpdates | None = None
    if cfg.resume is None:
        # A crashed rerun must not leave the previous result; a rejected request keeps it.
        claim_summary(run_dir, "td3")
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
        if mirror is not None and (mirror.n_obs, mirror.n_act) != (n_obs, n_act):
            raise ValueError(
                f"mirror_map is for {mirror.n_obs} observations and {mirror.n_act} actions, "
                f"the environment has {n_obs} and {n_act}"
            )
        mirror_t = mirror.tensors(device) if mirror is not None else None
        low_dof = n_act <= 16
        actor_hidden_dim = cfg.actor_hidden_dim or (256 if low_dof else 512)
        critic_hidden_dim = cfg.critic_hidden_dim or (512 if low_dof else 1024)
        gamma = cfg.gamma if cfg.gamma is not None else (0.97 if low_dof else 0.99)

        obs_normalizer = (
            EmpiricalNormalization(shape=n_obs, device=device)
            if cfg.obs_normalization
            else None
        )
        reward_normalizer = (
            RewardNormalizer(
                cfg.num_envs,
                gamma=gamma,
                g_max=min(abs(cfg.v_min), abs(cfg.v_max)),
                device=device,
            )
            if cfg.reward_normalization
            else None
        )
        actor_cls = (
            partial(SymmetricActor, *mirror_t)
            if mirror_t is not None and cfg.mirror_actor
            else Actor
        )
        actor = actor_cls(
            n_obs=n_obs,
            n_act=n_act,
            num_envs=cfg.num_envs,
            init_scale=cfg.init_scale,
            hidden_dim=actor_hidden_dim,
            std_min=cfg.std_min,
            std_max=cfg.std_max,
            device=device,
        )
        qnet = Critic(
            n_obs=n_obs,
            n_act=n_act,
            num_atoms=cfg.num_atoms,
            v_min=cfg.v_min,
            v_max=cfg.v_max,
            hidden_dim=critic_hidden_dim,
            device=device,
        )
        qnet_target = copy.deepcopy(qnet)

        use_fused = device.type == "cuda"
        q_optimizer = optim.AdamW(
            qnet.parameters(),
            lr=cfg.critic_lr,
            weight_decay=cfg.weight_decay,
            fused=use_fused,
            capturable=use_graph,
        )
        actor_optimizer = optim.AdamW(
            actor.parameters(),
            lr=cfg.actor_lr,
            weight_decay=cfg.weight_decay,
            fused=use_fused,
            capturable=use_graph,
        )

        rb = SimpleReplayBuffer(
            n_env=cfg.num_envs,
            buffer_size=max(cfg.num_steps + 1, cfg.buffer_size),
            n_obs=n_obs,
            n_act=n_act,
            n_steps=cfg.num_steps,
            gamma=gamma,
            device=device,
            obs_dtype=(
                torch.float16 if cfg.obs_store_dtype == "float16" else torch.float32
            ),
        )

        # With overlap the updates draw from their own random state, the step from the global one.
        if overlapped:
            overlap = OverlappedUpdates(device, cfg.seed)
        update_rng = overlap.generator if overlap is not None else None

        q_params = list(qnet.parameters())
        q_tgt_params = list(qnet_target.parameters())

        _step = partial(optimizer_step, scaler=scaler, max_grad_norm=cfg.max_grad_norm)

        def critic_loss_fn(
            obs_b: torch.Tensor,
            act_b: torch.Tensor,
            rewards_b: torch.Tensor,
            next_obs_b: torch.Tensor,
            bootstrap: torch.Tensor,
            discount: torch.Tensor,
            noise: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            with autocast(
                device_type=amp_dev,
                dtype=amp_dtype,
                enabled=use_amp,
                cache_enabled=not use_graph,
            ):
                with torch.no_grad():
                    # Target policy smoothing; as in FastTD3 the online actor proposes
                    # next actions (no target actor).
                    next_act = (actor(next_obs_b) + noise).clamp(-1.0, 1.0)
                    q1_proj, q2_proj = qnet_target.projection(
                        next_obs_b, next_act, rewards_b, bootstrap, discount
                    )
                    if cfg.use_cdq:
                        q1_val = qnet_target.get_value(q1_proj)
                        q2_val = qnet_target.get_value(q2_proj)
                        q1_proj = q2_proj = torch.where(
                            (q1_val < q2_val).unsqueeze(1), q1_proj, q2_proj
                        )
                qf1, qf2 = qnet(obs_b, act_b)
                qf_loss = (
                    -(q1_proj * F.log_softmax(qf1.float(), dim=1)).sum(dim=1).mean()
                    - (q2_proj * F.log_softmax(qf2.float(), dim=1)).sum(dim=1).mean()
                )
            q_mean = qnet.get_value(F.softmax(qf1.detach().float(), dim=1)).mean()
            return qf_loss, q_mean

        def actor_loss_fn(obs_b: torch.Tensor) -> torch.Tensor:
            with autocast(
                device_type=amp_dev,
                dtype=amp_dtype,
                enabled=use_amp,
                cache_enabled=not use_graph,
            ):
                qf1, qf2 = qnet(obs_b, actor(obs_b))
                q1 = qnet.get_value(F.softmax(qf1.float(), dim=1))
                q2 = qnet.get_value(F.softmax(qf2.float(), dim=1))
                q = torch.minimum(q1, q2) if cfg.use_cdq else 0.5 * (q1 + q2)
                return -q.mean()

        if cfg.compile:
            critic_loss_fn = torch.compile(critic_loss_fn)
            actor_loss_fn = torch.compile(actor_loss_fn)

        def prepare(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
            act_b = batch["actions"]
            dones = batch["next"]["dones"].bool()
            truncations = batch["next"]["truncations"].bool()
            noise = torch.randn(act_b.shape, device=device, generator=update_rng)
            return {
                "obs": batch["observations"],
                "act": act_b,
                "rewards": batch["next"]["rewards"],
                "next_obs": batch["next"]["observations"],
                # Time-outs bootstrap from the true final observation; terminations do not.
                "bootstrap": (truncations | ~dones).float(),
                "discount": gamma ** batch["next"]["effective_n_steps"],
                "noise": (noise * cfg.policy_noise).clamp(
                    -cfg.noise_clip, cfg.noise_clip
                ),
            }

        def update_step(
            d: dict[str, torch.Tensor], with_actor: bool
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            qf_loss, q_mean = critic_loss_fn(
                d["obs"],
                d["act"],
                d["rewards"],
                d["next_obs"],
                d["bootstrap"],
                d["discount"],
                d["noise"],
            )
            _step(q_optimizer, qf_loss)
            actor_loss = None
            if with_actor:
                actor_loss = actor_loss_fn(d["obs"])
                _step(actor_optimizer, actor_loss)
                # The critic's gradients from this loss are discarded at its next zero_grad.
                actor_loss = actor_loss.detach()
            with torch.no_grad():
                torch._foreach_lerp_(q_tgt_params, q_params, cfg.tau)
            return qf_loss.detach(), q_mean, actor_loss

        graphs = (
            UpdateGraphs(update_step, n_variants=min(cfg.policy_frequency, 2))
            if use_graph
            else None
        )

        run_id = resume_settings("td3", cfg)
        components: dict[str, Any] = {
            "actor": actor,
            "qnet": qnet,
            "qnet_target": qnet_target,
            "actor_optimizer": actor_optimizer,
            "q_optimizer": q_optimizer,
        }
        if scaler.is_enabled():
            components["scaler"] = scaler
        if obs_normalizer is not None:
            components["obs_normalizer"] = obs_normalizer
        if reward_normalizer is not None:
            components["reward_normalizer"] = reward_normalizer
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
            train_wall_s = counters["train_wall_s"]
            learning_curve = counters["learning_curve"]
            claim_summary(run_dir, "td3")
            if reward_normalizer is not None:
                reward_normalizer.G.zero_()  # the resumed run starts new episodes
        start_updates = updates
        step_num = start_step

        # Resumed runs draw new starts, away from the evaluation seeds.
        reset_offset = 1_000_000 + start_step if start_step > 0 else 0
        obs = envs.reset(seed=cfg.seed + reset_offset)
        dones: torch.Tensor | None = None
        last_qf_loss = torch.zeros((), device=device)
        last_q_mean = torch.zeros((), device=device)
        last_actor_loss = torch.zeros((), device=device)
        has_cpu_env = has_cpu_registration(cfg.env_id)
        t_seg = time.perf_counter()

        def run_updates() -> None:
            nonlocal updates, last_qf_loss, last_q_mean, last_actor_loss
            for _ in range(cfg.num_updates):
                batch = rb.sample(batch_per_env, generator=update_rng)
                if mirror_replay:
                    batch = mirror_batch(batch, mirror_t)
                with torch.no_grad():
                    if obs_normalizer is not None:
                        batch["observations"] = obs_normalizer(
                            batch["observations"], update=False
                        )
                        batch["next"]["observations"] = obs_normalizer(
                            batch["next"]["observations"], update=False
                        )
                    if reward_normalizer is not None:
                        batch["next"]["rewards"] = reward_normalizer(
                            batch["next"]["rewards"]
                        )
                updates += 1
                with_actor = updates % cfg.policy_frequency == 0
                data = prepare(batch)
                step_fn = graphs.step if graphs is not None else update_step
                qf_loss, q_mean, actor_loss = step_fn(data, with_actor)
                last_qf_loss, last_q_mean = qf_loss, q_mean
                if actor_loss is not None:
                    last_actor_loss = actor_loss

        def save_state(wall_s: float) -> None:
            save_training_state(
                run_dir / "training_state.pt",
                run=run_id,
                components=components,
                generators=generators,
                counters={
                    "global_step": step_num,
                    "updates": updates,
                    "train_wall_s": wall_s,
                    "learning_curve": learning_curve,
                },
            )

        stopped_by_wall = False
        for global_step in range(start_step, cfg.max_global_steps):
            if (
                cfg.max_wall_minutes > 0.0
                and global_step > start_step
                and time.perf_counter() - t_start >= 60.0 * cfg.max_wall_minutes
            ):
                stopped_by_wall = True
                break
            # A resumed run refills its empty buffer before the first update.
            learn = global_step >= start_step + cfg.learning_starts
            with torch.no_grad():
                if obs_normalizer is not None and mirror_t is not None:
                    # Statistics of the observations and their mirror images stay mirror symmetric.
                    obs_normalizer.update(
                        torch.cat([obs, obs[:, mirror_t[0]] * mirror_t[1]])
                    )
                norm_obs = (
                    obs_normalizer(obs, update=mirror_t is None)
                    if obs_normalizer is not None
                    else obs
                )
                if global_step < cfg.learning_starts:
                    actions = torch.empty(
                        (cfg.num_envs, n_act), dtype=torch.float32, device=device
                    ).uniform_(-1.0, 1.0)
                else:
                    actions = actor.explore(norm_obs, dones=dones)

            if learn and overlap is not None:
                # The step writes nothing the updates read: the normalizer statistics and the
                # transition are stored after both. Compilation and graph capture run alone.
                alone = updates - start_updates < cfg.policy_frequency or (
                    graphs is not None and not graphs.ready
                )
                overlap.start(run_updates, alone=alone)
            next_obs, rewards, next_dones, infos = envs.step(actions)
            if overlap is not None:
                overlap.wait()
            if reward_normalizer is not None:
                reward_normalizer.update_stats(rewards, next_dones)
            rb.extend(
                {
                    "observations": obs,
                    "actions": actions,
                    "next": {
                        "observations": infos["terminal_obs"],
                        "rewards": rewards,
                        "truncations": infos["time_outs"],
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
                print(
                    f"[TD3] step={step_num}/{cfg.max_global_steps} "
                    f"env_steps={step_num * cfg.num_envs} "
                    f"sps={step_num * cfg.num_envs / max(elapsed, 1e-8):.0f} "
                    f"rew={float(rewards.mean()):.3f} q={float(last_q_mean):.3f} "
                    f"qf_loss={float(last_qf_loss):.3f}",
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
        peak_cuda_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2)
            if device.type == "cuda"
            else 0.0
        )

        save_state(train_wall_s)
        ckpt_path = run_dir / "model_final.pt"
        cfg_dict = {
            **asdict(cfg),
            "run_dir": str(run_dir),
            "mirror_map": None if cfg.mirror_map is None else str(cfg.mirror_map),
            "resume": None if cfg.resume is None else str(cfg.resume),
            "resolved_gamma": gamma,
            "resolved_actor_hidden_dim": actor_hidden_dim,
            "resolved_critic_hidden_dim": critic_hidden_dim,
            "effective_batch_size": effective_batch_size,
        }
        torch.save(
            {
                "actor": actor.state_dict(),
                "qnet": qnet.state_dict(),
                "qnet_target": qnet_target.state_dict(),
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
                    actor, obs_normalizer, envs.action_low, envs.action_high
                ),
                obs_dim=n_obs,
                act_dim=n_act,
                checkpoint_path=ckpt_path,
                output_path=onnx_target,
                framework="td3",
                task_id=cfg.env_id,
                global_step=step_num,
            )
        else:
            onnx_target.unlink(missing_ok=True)
            Path(f"{onnx_target}.manifest.json").unlink(missing_ok=True)

        total_env_steps = step_num * cfg.num_envs
        summary: dict[str, Any] = {
            "method": "td3",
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
            "peak_torch_cuda_mb": peak_cuda_mb,
            "peak_rss_mb": peak_rss_mb(),
            "eval_episodes": cfg.eval_episodes if has_cpu_env else 0,
            "eval_return": None,
            "eval_solved_rate": None,
            "eval_any_step_solved_rate": None,
            "eval_episode_length": None,
            "learning_curve": learning_curve,
            "checkpoint": str(ckpt_path),
            "onnx_bundle": str(onnx_path) if onnx_path is not None else None,
            "manifest": None,
            "last_qf_loss": float(last_qf_loss),
            "last_q_mean": float(last_q_mean),
            "last_actor_loss": float(last_actor_loss),
        }
        if not has_cpu_env and cfg.eval_episodes > 0:
            summary["eval_skipped_reason"] = (
                f"No CPU Gymnasium registration for {cfg.env_id!r}"
            )

        eval_solved: float | None = None
        if cfg.eval_episodes > 0 and has_cpu_env:
            mimic_clips = cfg.eval_mimic_clips if cfg.env_id == "myoMimic-v0" else 0
            ev_kwargs: dict[str, Any] = {
                "env_id": cfg.env_id,
                "actor": actor,
                "obs_normalizer": obs_normalizer,
                "action_low": envs.action_low,
                "action_high": envs.action_high,
                "seed": cfg.seed,
                "device": device,
                "task_kwargs": envs.task_kwargs,
            }
            has_point = bool(learning_curve) and (
                learning_curve[-1]["global_step"] == step_num
            )
            # A point restored by --resume may have used another eval_episodes.
            if has_point and step_num > start_step:
                # Reuse the last learning-curve point; only add the clip evaluation.
                ev_final = dict(learning_curve[-1])
                if mimic_clips != 0:
                    ev_m = evaluate_actor(
                        **ev_kwargs, episodes=0, mimic_clips=mimic_clips
                    )
                    if "mimic_eval" in ev_m:
                        ev_final["mimic_eval"] = ev_m["mimic_eval"]
            else:
                ev_final = evaluate_actor(
                    **ev_kwargs, episodes=cfg.eval_episodes, mimic_clips=mimic_clips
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
    """Console entry point ``myosuite-td3``."""
    summary = train_td3(tyro.cli(TD3Config, args=argv))
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "learning_curve"}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
