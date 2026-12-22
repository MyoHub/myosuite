# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The distribution-matching reward (``myosuite.terms.distribution_reward``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy import stats
from sklearn.mixture import GaussianMixture

from myosuite.terms.distribution_reward import (
    DistributionMatchingCfg,
    GaussianMixtureSpec,
    density_ratio,
    distribution_matching_reward,
    mixture_log_density,
)
from myosuite.utils.density_estimator import KernelDensity, RunningGaussian

pytestmark = pytest.mark.tier1

MEAN = np.array([0.3, -1.0])
COV = np.array([[0.5, 0.2], [0.2, 0.8]])


def _backend(name: str) -> tuple[Any, dict[str, Any]]:
    """The array module and its arrays' device keyword, for numpy or a torch device."""
    if name == "numpy":
        return np, {}
    torch = pytest.importorskip("torch")
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return torch, {"device": name}


def _bimodal(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.normal(-2.0, 0.4, (n // 2, 2)), rng.normal(2.0, 0.6, (n - n // 2, 2))]
    )


def test_a_gaussian_matches_scipy() -> None:
    spec = GaussianMixtureSpec.from_gaussian(MEAN, COV)
    x = np.random.default_rng(1).normal(size=(50, 2))
    expected = stats.multivariate_normal(MEAN, COV).logpdf(x)
    np.testing.assert_allclose(
        mixture_log_density(np, x, spec), expected, rtol=0, atol=1e-10
    )
    assert np.ndim(mixture_log_density(np, x[0], spec)) == 0  # one env: a scalar
    np.testing.assert_allclose(spec.covariances[0], COV, atol=1e-12)


def test_a_fitted_mixture_matches_scikit_learn() -> None:
    samples = _bimodal(2000)
    spec = GaussianMixtureSpec.from_samples(samples, n_components=2, seed=3)
    fitted = GaussianMixture(
        2, covariance_type="full", reg_covar=1e-6, random_state=3
    ).fit(samples)
    x = np.random.default_rng(2).normal(scale=3.0, size=(100, 2))
    np.testing.assert_allclose(
        mixture_log_density(np, x, spec), fitted.score_samples(x), atol=1e-9
    )


def test_bic_finds_the_two_modes() -> None:
    assert (
        GaussianMixtureSpec.from_samples(_bimodal(2000), max_components=4).n_components
        == 2
    )


def test_bic_tries_no_more_components_than_samples() -> None:
    samples = np.random.default_rng(0).normal(size=5)
    assert 1 <= GaussianMixtureSpec.from_samples(samples).n_components <= 5


def test_torch_matches_numpy() -> None:
    torch = pytest.importorskip("torch")
    spec = GaussianMixtureSpec.from_samples(_bimodal(1000), n_components=2)
    x = np.random.default_rng(3).normal(scale=2.0, size=(64, 2))
    expected = mixture_log_density(np, x, spec)
    got64 = mixture_log_density(torch, torch.as_tensor(x, dtype=torch.float64), spec)
    got32 = mixture_log_density(torch, torch.as_tensor(x, dtype=torch.float32), spec)
    np.testing.assert_allclose(got64.numpy(), expected, atol=1e-10)
    np.testing.assert_allclose(got32.numpy(), expected, atol=1e-4)


def test_jax_can_trace_a_mixture_twice() -> None:
    """The target's arrays cached in one jit trace were reused by the next, which JAX refuses."""
    jax = pytest.importorskip("jax")
    spec = GaussianMixtureSpec.from_gaussian(MEAN, COV)
    x = np.random.default_rng(6).normal(size=(8, 2))
    for frames in (x, x[:4]):  # another shape, so another trace
        log_p = jax.jit(lambda v: mixture_log_density(jax.numpy, v, spec))(frames)
        np.testing.assert_allclose(
            log_p, mixture_log_density(np, frames, spec), rtol=1e-5
        )


def test_each_context_has_its_own_mixture() -> None:
    wide = GaussianMixtureSpec.from_gaussian(MEAN, COV)
    two = GaussianMixtureSpec.from_samples(_bimodal(1000), n_components=2)
    stacked = GaussianMixtureSpec.stack([wide, two])
    assert stacked.n_contexts == 2 and stacked.n_components == 2
    x = np.random.default_rng(4).normal(size=(6, 2))
    context = np.array([0, 1, 0, 1, 1, 0])
    expected = np.where(
        context == 0, mixture_log_density(np, x, wide), mixture_log_density(np, x, two)
    )
    np.testing.assert_allclose(
        mixture_log_density(np, x, stacked, context), expected, atol=1e-10
    )
    np.testing.assert_allclose(
        mixture_log_density(np, x[0], stacked, 0), expected[0], atol=1e-10
    )
    with pytest.raises(ValueError, match="context"):
        mixture_log_density(np, x, stacked)


def test_save_and_load_round_trip(tmp_path: Any) -> None:
    spec = GaussianMixtureSpec.from_gaussian(
        MEAN, COV, feature_names=("yaw rate (deg/s)", "pitch rate (deg/s)")
    )
    spec.save(tmp_path / "head.npz")
    loaded = GaussianMixtureSpec.load(tmp_path / "head.npz")
    assert loaded.feature_names == spec.feature_names
    x = np.random.default_rng(5).normal(size=(10, 2))
    np.testing.assert_array_equal(
        mixture_log_density(np, x, loaded), mixture_log_density(np, x, spec)
    )


def test_invalid_mixtures_are_refused() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        GaussianMixtureSpec(np.array([0.5, 0.2]), np.zeros((2, 1)), np.ones((2, 1, 1)))
    with pytest.raises(ValueError, match="shapes"):
        GaussianMixtureSpec(np.array([1.0]), np.zeros((1, 2)), np.ones((1, 1, 1)))
    with pytest.raises(ValueError, match="upper triangular"):
        GaussianMixtureSpec(
            np.array([1.0]), np.zeros((1, 2)), np.array([[[1.0, 0.0], [0.5, 1.0]]])
        )
    with pytest.raises(ValueError, match="positive diagonal"):
        GaussianMixtureSpec(np.array([1.0]), np.zeros((1, 1)), -np.ones((1, 1, 1)))
    with pytest.raises(ValueError, match="symmetric"):
        GaussianMixtureSpec.from_gaussian([0.0, 0.0], [[1.0, 0.5], [0.0, 1.0]])
    with pytest.raises(ValueError, match="must be finite"):
        GaussianMixtureSpec.from_gaussian([np.nan], [[1.0]])
    yaw = GaussianMixtureSpec.from_gaussian([0.0], [[1.0]], feature_names=("yaw rate",))
    pitch = GaussianMixtureSpec.from_gaussian(
        [0.0], [[1.0]], feature_names=("pitch rate",)
    )
    unnamed = GaussianMixtureSpec.from_gaussian([0.0], [[1.0]])
    with pytest.raises(ValueError, match="same features"):
        GaussianMixtureSpec.stack([yaw, pitch])
    assert GaussianMixtureSpec.stack([unnamed, yaw]).feature_names == ("yaw rate",)


def test_the_mean_reward_is_minus_the_kl_divergence() -> None:
    """Under the policy's distribution q the mean of ``log p* - log q`` is ``-KL(q || p*)``, 0 only at q = p*."""
    rng = np.random.default_rng(10)
    target = GaussianMixtureSpec.from_gaussian([0.0], [[1.0]])
    for sd in (0.2, 1.0, 2.0):
        x = rng.normal(0.0, sd, (200_000, 1))
        q = RunningGaussian(1, decay=1.0, reg=0.0)
        q.update(np, x)
        reward = density_ratio(np, x, target, q, clip=1e9)["dense"].mean()
        kl = np.log(1.0 / sd) + (sd**2) / 2.0 - 0.5
        assert reward == pytest.approx(-kl, abs=0.01)
    # without the estimator the narrow distribution wins: log p* alone rewards the mode, not the spread
    narrow, matched = (
        rng.normal(0.0, 0.2, (100_000, 1)),
        rng.normal(0.0, 1.0, (100_000, 1)),
    )
    assert (
        density_ratio(np, narrow, target)["dense"].mean()
        > density_ratio(np, matched, target)["dense"].mean()
    )


class _Accessor:
    def __init__(self, x: np.ndarray) -> None:
        self.x = x

    def array_module(self) -> Any:
        return np


def test_the_term_scores_before_it_learns() -> None:
    target = GaussianMixtureSpec.stack(
        [
            GaussianMixtureSpec.from_gaussian([0.0], [[1.0]]),
            GaussianMixtureSpec.from_gaussian([5.0], [[1.0]]),
        ]
    )
    ests = [RunningGaussian(1, min_samples=1) for _ in range(2)]
    cfg = DistributionMatchingCfg(
        feature=lambda a, state: a.x,
        target=target,
        estimator=ests,
        context_key="phase",
        clip=50.0,
    )
    x = np.array([[5.0], [0.0], [5.0]])
    out = distribution_matching_reward(
        _Accessor(x), {"phase": np.array([1, 0, 1])}, distribution=cfg, pose_thd=0.1
    )
    np.testing.assert_array_equal(
        out["log_q"], np.zeros(3)
    )  # nothing seen before this frame
    np.testing.assert_allclose(out["log_p"], np.full(3, -0.5 * np.log(2 * np.pi)))
    assert [e.seen for e in ests] == [1, 2]  # each context learns from its own frames
    assert not out["solved"].any() and not out["done"].any()


def test_a_non_finite_frame_is_paid_nothing_and_does_not_poison_the_estimator() -> None:
    """A diverged env's NaN frame pays 0; the estimator stays finite on every update path."""
    target = GaussianMixtureSpec.from_gaussian([0.0], [[1.0]])
    x = np.array([[0.5], [np.nan], [-1.0]])

    def run(xp: Any, frames: Any, state: dict[str, Any], **kwargs: Any) -> Any:
        accessor = SimpleNamespace(x=frames, array_module=lambda: xp)
        cfg = DistributionMatchingCfg(
            feature=lambda a, s: a.x, **{"target": target, **kwargs}
        )
        return distribution_matching_reward(accessor, state, distribution=cfg)["dense"]

    whole = RunningGaussian(1, decay=1.0, min_samples=1)
    dense = run(np, x, {}, estimator=whole)
    assert dense[1] == 0.0 and np.isfinite(dense).all()
    mean, _ = whole.moments(np, x[:1])
    assert whole.seen == 3 and mean[0] == pytest.approx(
        0.0
    )  # learnt 0.5, 0.5 (in NaN's place), -1
    masked = RunningGaussian(1, min_samples=1)
    run(np, x, {"m": np.array([True, True, False])}, estimator=masked, mask_key="m")
    assert masked.seen == 1  # the NaN frame and the masked-out frame are not learnt
    stacked = GaussianMixtureSpec.stack([target, target])
    per_context = [RunningGaussian(1, min_samples=1) for _ in range(2)]
    run(
        np,
        x,
        {"c": np.array([0, 0, 1])},
        target=stacked,
        estimator=per_context,
        context_key="c",
    )
    assert [e.seen for e in per_context] == [1, 1]
    one = RunningGaussian(1, min_samples=1)
    assert run(np, x[1], {}, estimator=one) == 0.0 and one.seen == 0
    alone = RunningGaussian(1, min_samples=1)  # one env, diverged: a zero frame instead
    run(np, x[1:2], {}, estimator=alone)
    assert np.isfinite(run(np, x[:1], {}, estimator=alone)).all()
    torch = pytest.importorskip("torch")
    kde = KernelDensity(1)
    dense_t = run(torch, torch.as_tensor(x), {}, estimator=kde)
    assert dense_t[1] == 0.0 and torch.isfinite(dense_t).all() and kde.count == 3
    assert torch.isfinite(kde.buffer[:3]).all()


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
@pytest.mark.parametrize("rejected", [[np.nan, 8.0], [np.nan, 0.0], [1e25, 8.0]])
def test_a_step_without_a_finite_frame_teaches_a_zero_frame(
    backend: str, rejected: list[float]
) -> None:
    """The finite coordinate of a rejected frame does not change the next frame's reward. A value whose square
    overflows float32 is rejected like NaN."""
    xp, kwargs = _backend(backend)
    estimator = RunningGaussian(2, decay=1.0, min_samples=1)
    cfg = DistributionMatchingCfg(
        feature=lambda a, s: a.x,
        target=GaussianMixtureSpec.from_gaussian([0.0, 0.0], np.eye(2)),
        estimator=estimator,
    )
    for frame, reward in ((rejected, 0.0), ([0.0, 0.0], -10.0)):
        accessor = SimpleNamespace(
            x=xp.asarray([frame], dtype=xp.float32, **kwargs), array_module=lambda: xp
        )
        out = distribution_matching_reward(accessor, {}, distribution=cfg)
        assert float(out["dense"][0]) == reward
        assert not bool(estimator.mean.any())


def test_each_context_has_its_own_estimator() -> None:
    """Per context the mean reward is ``-KL(q(x|z) || p*(x|z))``; one estimator pooled over contexts is refused."""
    target = GaussianMixtureSpec.stack(
        [
            GaussianMixtureSpec.from_gaussian([0.0], [[1.0]]),
            GaussianMixtureSpec.from_gaussian([3.0], [[1.0]]),
        ]
    )
    rng = np.random.default_rng(11)
    sds, n = (0.5, 1.5), 100_000
    context = np.repeat([0, 1], n)
    x = np.concatenate([rng.normal(0.0, sds[0], n), rng.normal(3.0, sds[1], n)])[
        :, None
    ]
    q = [RunningGaussian(1, decay=1.0, reg=0.0) for _ in sds]
    for k, est in enumerate(q):
        est.update(np, x[context == k])
    dense = density_ratio(np, x, target, q, context=context, clip=1e9)["dense"]
    for k, sd in enumerate(sds):
        kl = np.log(1.0 / sd) + sd**2 / 2.0 - 0.5
        assert dense[context == k].mean() == pytest.approx(-kl, abs=0.01)
    torch = pytest.importorskip("torch")
    dense_t = density_ratio(
        torch, torch.as_tensor(x), target, q, context=torch.as_tensor(context), clip=1e9
    )["dense"]
    np.testing.assert_allclose(dense_t.numpy(), dense, atol=1e-6)
    with pytest.raises(ValueError, match="one estimator per context"):
        density_ratio(np, x, target, RunningGaussian(1), context=context)
    with pytest.raises(ValueError, match="1 estimators for 2 contexts"):
        DistributionMatchingCfg(
            feature=lambda a, s: a.x, target=target, estimator=q[:1], context_key="c"
        )
    with pytest.raises(ValueError, match="per-context target"):
        density_ratio(np, x, GaussianMixtureSpec.from_gaussian([0.0], [[1.0]]), q)


def test_masked_frames_are_paid_nothing_and_not_learned() -> None:
    target = GaussianMixtureSpec.from_gaussian([0.0], [[1.0]])
    kde = KernelDensity(1)
    cfg = DistributionMatchingCfg(
        feature=lambda a, state: a.x, target=target, estimator=kde, mask_key="counted"
    )
    x = np.array([[0.5], [3.0], [-1.0]])
    counted = np.array([True, False, True])
    out = distribution_matching_reward(
        _Accessor(x), {"counted": counted}, distribution=cfg
    )
    assert out["dense"][1] == 0.0 and out["dense"][0] != 0.0
    assert out["log_p"][1] == pytest.approx(stats.norm.logpdf(3.0))  # still reported
    assert kde.count == 2
    np.testing.assert_array_equal(kde.buffer[:2], x[counted])
    # no counted frame: nothing paid, nothing learned
    out = distribution_matching_reward(
        _Accessor(x), {"counted": np.zeros(3, dtype=bool)}, distribution=cfg
    )
    assert not out["dense"].any() and kde.count == 2


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_partial_mask_on_torch_matches_numpy(device: str) -> None:
    """The batched path of an mjlab term: some frames of each step masked out, one step entirely, on torch (CPU and
    GPU) as on numpy, with the estimator learning only the counted frames."""
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")

    class _XpAccessor:
        def __init__(self, x: Any, xp: Any) -> None:
            self.x, self.xp = x, xp

        def array_module(self) -> Any:
            return self.xp

    target = GaussianMixtureSpec.from_gaussian([0.0, 1.0], [[1.0, 0.2], [0.2, 2.0]])
    rng = np.random.default_rng(3)
    steps = [rng.normal(size=(8, 2)) for _ in range(4)]
    masks = [rng.random(8) < 0.5 for _ in range(4)]
    masks[2][:] = False
    masks[0][:2] = True  # the estimator has two samples after the first step

    def run(xp: Any, convert: Any) -> tuple[list[np.ndarray], int]:
        kde = KernelDensity(2, min_samples=2)
        cfg = DistributionMatchingCfg(
            feature=lambda a, state: a.x, target=target, estimator=kde, mask_key="m"
        )
        dense = []
        for x, m in zip(steps, masks):
            out = distribution_matching_reward(
                _XpAccessor(convert(x), xp), {"m": convert(m)}, distribution=cfg
            )
            dense.append(
                np.asarray(out["dense"].cpu() if xp is torch else out["dense"])
            )
        return dense, kde.count

    expected, count = run(np, lambda a: a)
    got, torch_count = run(torch, lambda a: torch.as_tensor(a, device=device))
    assert count == torch_count == sum(int(m.sum()) for m in masks)
    for e, g, m in zip(expected, got, masks):
        np.testing.assert_allclose(g, e, atol=1e-10)
        assert not g[~m].any()
    assert (
        np.abs(expected[3][masks[3]]).sum() > 0
    )  # the estimator corrects the later steps


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_warmed_step_reads_nothing_back_from_the_device(device: str) -> None:
    """Without a mask, a warmed kernel-density step makes no device sync on a finite, a mixed and an all-invalid
    batch: no ``aten._local_scalar_dense`` (``.item()`` or a 0-d tensor index) and nothing ``HostSyncCounter`` counts.
    """
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from torch.utils._python_dispatch import TorchDispatchMode

    from myosuite.tests.support.host_sync import HostSyncCounter

    class ScalarReads(TorchDispatchMode):
        """Counts ``aten._local_scalar_dense``, which a 0-d tensor index calls below ``HostSyncCounter``."""

        def __init__(self) -> None:
            super().__init__()
            self.count = 0

        def __torch_dispatch__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            self.count += func is torch.ops.aten._local_scalar_dense.default
            return func(*args, **(kwargs or {}))

    cfg = DistributionMatchingCfg(
        feature=lambda a, s: a.x,
        target=GaussianMixtureSpec.from_gaussian([0.0, 0.0], np.eye(2)),
        estimator=KernelDensity(2, capacity=64),
    )

    def accessor(rows: Any) -> SimpleNamespace:
        x = torch.as_tensor(np.asarray(rows), dtype=torch.float32, device=device)
        return SimpleNamespace(x=x, array_module=lambda: torch)

    rng = np.random.default_rng(0)
    for _ in range(40):  # fills the buffer of 64 samples
        distribution_matching_reward(
            accessor(rng.normal(size=(2, 2))), {}, distribution=cfg
        )
    for rows in (
        [[1.0, 2.0], [2.0, 3.0]],
        [[np.nan, 8.0], [2.0, 3.0]],
        [[np.nan, 8.0], [np.nan, 0.0]],
    ):
        frames = accessor(rows)
        with HostSyncCounter(package_only=True) as syncs, ScalarReads() as reads:
            distribution_matching_reward(frames, {}, distribution=cfg)
        assert (syncs.total, reads.count) == (0, 0), (rows, reads.count, syncs.report())


@pytest.mark.parametrize("entry", ["cfg", "density_ratio"])
def test_one_estimator_instance_for_two_contexts_is_refused(entry: str) -> None:
    """A shared instance learns both contexts' frames: with means 0 and 10 its mean of 5 pays +2.1 per frame, where
    two instances pay -6.9."""
    target = GaussianMixtureSpec.stack(
        [
            GaussianMixtureSpec.from_gaussian([0.0], np.eye(1)),
            GaussianMixtureSpec.from_gaussian([10.0], np.eye(1)),
        ]
    )
    shared = [RunningGaussian(1, decay=1.0, min_samples=1)] * 2
    with pytest.raises(ValueError, match="its own estimator instance"):
        if entry == "cfg":
            DistributionMatchingCfg(
                feature=lambda a, s: a.x,
                target=target,
                estimator=shared,
                context_key="z",
            )
        else:
            density_ratio(
                np, np.array([[0.0], [10.0]]), target, shared, context=np.array([0, 1])
            )


@pytest.mark.parametrize("x", [[[1.0], [0.0]], [1.0, 2.0, 3.0], [[[1.0, 2.0]]]])
def test_a_feature_of_another_shape_is_refused_before_it_is_learnt(x: list) -> None:
    """Only ``(d,)`` and ``(N, d)`` with the target's ``d``: a ``(2, 1)`` batch for ``d = 2`` was scored as two frames
    and learnt as one."""
    estimator = RunningGaussian(2, min_samples=1)
    cfg = DistributionMatchingCfg(
        feature=lambda a, s: a.x,
        target=GaussianMixtureSpec.from_gaussian([0.0, 0.0], np.eye(2)),
        estimator=estimator,
    )
    accessor = SimpleNamespace(x=np.asarray(x), array_module=lambda: np)
    with pytest.raises(ValueError, match=r"\(d,\) or \(N, d\)"):
        distribution_matching_reward(accessor, {}, distribution=cfg)
    assert estimator.seen == 0 and estimator.mean is None


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
@pytest.mark.parametrize("counts", [True, False])
def test_one_frame_with_a_one_element_mask(backend: str, counts: bool) -> None:
    """One frame and a mask of shape ``(1,)``: the reward stays a scalar, and a false mask pays 0 and teaches
    nothing."""
    xp, kwargs = _backend(backend)
    estimator = RunningGaussian(2, min_samples=1)
    cfg = DistributionMatchingCfg(
        feature=lambda a, s: a.x,
        target=GaussianMixtureSpec.from_gaussian([0.0, 0.0], np.eye(2)),
        estimator=estimator,
        mask_key="m",
    )
    accessor = SimpleNamespace(
        x=xp.asarray([1.0, 2.0], dtype=xp.float64, **kwargs), array_module=lambda: xp
    )
    out = distribution_matching_reward(
        accessor, {"m": xp.asarray([counts], **kwargs)}, distribution=cfg
    )
    assert tuple(out["dense"].shape) == ()
    # log p*([1, 2]) under the standard Gaussian; q has learnt nothing yet
    expected = -np.log(2 * np.pi) - 2.5 if counts else 0.0
    assert float(out["dense"]) == pytest.approx(expected)
    assert estimator.seen == int(counts)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
def test_one_frame_with_a_one_element_context(backend: str) -> None:
    """One frame and a context of shape ``(1,)``: the reward stays a scalar, and that context's estimator learns."""
    xp, kwargs = _backend(backend)
    estimators = [RunningGaussian(1, min_samples=1) for _ in range(2)]
    cfg = DistributionMatchingCfg(
        feature=lambda a, s: a.x,
        target=GaussianMixtureSpec.stack(
            [GaussianMixtureSpec.from_gaussian([m], [[1.0]]) for m in (0.0, 5.0)]
        ),
        estimator=estimators,
        context_key="z",
    )
    accessor = SimpleNamespace(x=xp.asarray([5.0], **kwargs), array_module=lambda: xp)
    out = distribution_matching_reward(
        accessor, {"z": xp.asarray([1], **kwargs)}, distribution=cfg
    )
    assert tuple(out["dense"].shape) == ()
    assert float(out["dense"]) == pytest.approx(stats.norm.logpdf(0.0))
    assert [e.seen for e in estimators] == [0, 1]


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
def test_a_boolean_context_counts_as_zero_or_one(backend: str) -> None:
    """A boolean index selects rows, so both frames were scored under the one context that was true."""
    xp, kwargs = _backend(backend)
    target = GaussianMixtureSpec.stack(
        [GaussianMixtureSpec.from_gaussian([m], [[1.0]]) for m in (0.0, 5.0)]
    )
    x = xp.asarray([[5.0], [0.0]], **kwargs)
    log_p = mixture_log_density(xp, x, target, xp.asarray([True, False], **kwargs))
    assert log_p.tolist() == pytest.approx([stats.norm.logpdf(0.0)] * 2)


@pytest.mark.parametrize("key", ["context_key", "mask_key"])
def test_a_column_of_contexts_or_masks_is_refused(key: str) -> None:
    """``(N, 1)``, the shape of an mjlab command, gave an ``(N, N)`` reward."""
    target = GaussianMixtureSpec.from_gaussian([0.0, 0.0], np.eye(2))
    if key == "context_key":
        target = GaussianMixtureSpec.stack([target, target])
    cfg = DistributionMatchingCfg(
        feature=lambda a, s: a.x, target=target, **{key: "column"}
    )
    with pytest.raises(ValueError, match=r"must be \(\) or \(2,\)"):
        distribution_matching_reward(
            _Accessor(np.zeros((2, 2))),
            {"column": np.array([[0], [1]])},
            distribution=cfg,
        )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
def test_a_mask_of_zeros_and_ones_counts_like_a_boolean_one(backend: str) -> None:
    """On numpy an integer mask selected rows 0 and 1, so the estimator learnt the masked-out frame."""
    xp, kwargs = _backend(backend)
    estimator = RunningGaussian(1, decay=1.0, min_samples=1)
    cfg = DistributionMatchingCfg(
        feature=lambda a, s: a.x,
        target=GaussianMixtureSpec.from_gaussian([0.0], [[1.0]]),
        estimator=estimator,
        mask_key="m",
    )
    accessor = SimpleNamespace(
        x=xp.asarray([[1.0], [100.0], [3.0]], **kwargs), array_module=lambda: xp
    )
    out = distribution_matching_reward(
        accessor, {"m": xp.asarray([1, 0, 1], **kwargs)}, distribution=cfg
    )
    assert float(out["dense"][1]) == 0.0
    assert estimator.seen == 2 and float(estimator.mean[0]) == pytest.approx(2.0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("variance", "make", "huge"),
    [
        (1e-6, lambda: RunningGaussian(1, decay=1.0, min_samples=1), 1e18),
        (1.0, lambda: KernelDensity(1), 1e15),
    ],
    ids=["log_p", "log_q"],
)
def test_a_frame_whose_log_density_overflows_is_not_learnt(
    device: str, variance: float, make: Any, huge: float
) -> None:
    """A finite float32 value with a finite square, but an infinite log density: under a narrow target it was paid
    NaN, under a narrow estimate the bound."""
    torch, kwargs = _backend(device)
    cfg = DistributionMatchingCfg(
        feature=lambda a, s: a.x,
        target=GaussianMixtureSpec.from_gaussian([0.0], [[variance]]),
        estimator=make(),
    )
    outs = [
        distribution_matching_reward(
            SimpleNamespace(
                x=torch.tensor([[0.0], [value]], **kwargs), array_module=lambda: torch
            ),
            {},
            distribution=cfg,
        )
        for value in (0.0, huge, 0.0)
    ]
    assert float(outs[1]["dense"][1]) == 0.0
    # the estimate of the zero frames is as before the rejected one
    assert float(outs[2]["log_q"][0]) == pytest.approx(float(outs[1]["log_q"][0]))


@pytest.mark.parametrize("entry", ["cfg", "density_ratio"])
@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"estimator": RunningGaussian(2)}, "2 features for a target of 1"),
        ({"estimator": KernelDensity(2)}, "2 features for a target of 1"),
        ({"clip": 0.0}, "clip must be positive"),
        ({"clip": np.nan}, "clip must be positive"),
    ],
)
def test_settings_that_do_not_fit_the_target_are_refused(
    entry: str, wrong: dict[str, Any], message: str
) -> None:
    """An estimator of two features learnt a batch of one feature as pairs and scored it without an error."""
    target = GaussianMixtureSpec.from_gaussian([0.0], [[1.0]])
    with pytest.raises(ValueError, match=message):
        if entry == "cfg":
            DistributionMatchingCfg(feature=lambda a, s: a.x, target=target, **wrong)
        else:
            density_ratio(np, np.zeros((4, 1)), target, **wrong)


def test_an_integer_tensor_is_refused() -> None:
    """The target's arrays take the tensor's dtype, which truncated a precision of 0.5 to 0."""
    torch = pytest.importorskip("torch")
    target = GaussianMixtureSpec.from_gaussian([0.0], [[4.0]])
    with pytest.raises(ValueError, match="floating point"):
        mixture_log_density(torch, torch.tensor([[0], [1]]), target)


def test_a_mixture_copies_the_callers_arrays() -> None:
    """One buffer filled for each mixture in turn gave them all its last mean."""
    mean, specs = np.zeros(1), []
    for value in (1.0, 2.0):
        mean[:] = value
        specs.append(GaussianMixtureSpec.from_gaussian(mean, [[1.0]]))
    assert [s.means.item() for s in specs] == [1.0, 2.0]


def test_save_adds_the_suffix_that_load_reads(tmp_path: Any) -> None:
    spec = GaussianMixtureSpec.from_gaussian([0.5], [[0.04]])
    spec.save(tmp_path / "target")
    loaded = GaussianMixtureSpec.load(tmp_path / "target")
    np.testing.assert_array_equal(loaded.means, spec.means)
    assert (tmp_path / "target.npz").is_file()
