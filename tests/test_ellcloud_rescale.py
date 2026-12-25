"""Regression tests for `ellphi.ellcloud`."""

from __future__ import annotations

import numpy as np
import pytest

from ellphi import EllipseCloud, RescaleDiagnostics, coef_from_cov

from .factories import random_cloud


def test_rescale_returns_float_and_updates_arrays():
    """``EllipseCloud.rescale`` returns a float and rescales members."""

    rng = np.random.default_rng(2024)
    cloud = random_cloud(rng, n_ellipses=5)

    cov_before = cloud.cov.copy()
    coef_before = cloud.coef.copy()

    scale = cloud.rescale()

    assert isinstance(scale, float)
    np.testing.assert_allclose(cloud.cov, cov_before / scale**2)
    np.testing.assert_allclose(cloud.coef, coef_before * scale**2)


def test_rescale_diagnostics_type_and_scale_consistency():
    """``rescale(return_diagnostics=True)`` returns a RescaleDiagnostics."""

    rng = np.random.default_rng(2025)
    cloud = random_cloud(rng, n_ellipses=8)

    diag = cloud.rescale(return_diagnostics=True)

    assert isinstance(diag, RescaleDiagnostics)
    assert isinstance(diag.scale, float)
    assert diag.pre_summary.shape == (2,)
    assert diag.post_summary.shape == (2,)


def test_rescale_diagnostics_pre_post_relationship():
    """post_summary equals pre_summary / scale."""

    rng = np.random.default_rng(2026)
    cloud = random_cloud(rng, n_ellipses=10)

    diag = cloud.rescale(return_diagnostics=True)

    np.testing.assert_allclose(diag.post_summary, diag.pre_summary / diag.scale)


def test_rescale_default_matches_diagnostics_scale():
    """Default (no diagnostics) scale matches diagnostics.scale."""

    rng = np.random.default_rng(2027)
    cloud_a = random_cloud(rng, n_ellipses=6)

    rng2 = np.random.default_rng(2027)
    cloud_b = random_cloud(rng2, n_ellipses=6)

    scale = cloud_a.rescale()
    diag = cloud_b.rescale(return_diagnostics=True)

    assert scale == diag.scale


def _cloud_from_covs(covs) -> EllipseCloud:
    covs = np.asarray(covs, dtype=float)
    means = np.arange(covs.shape[0] * covs.shape[1], dtype=float)
    return EllipseCloud.from_cov(means.reshape(covs.shape[:2]), covs)


def _volume_radii(covs: np.ndarray) -> np.ndarray:
    return np.linalg.det(covs) ** (1.0 / (2 * covs.shape[-1]))


@pytest.mark.parametrize("measure_kwargs", [{}, {"measure": "legacy"}])
@pytest.mark.parametrize("method", ["median", "average"])
@pytest.mark.parametrize("seed", range(10))
def test_rescale_legacy_2d_is_numerically_unchanged(seed, method, measure_kwargs):
    """The 2D default reproduces the original per-axis rule bit for bit."""
    cloud = random_cloud(np.random.default_rng(seed), n_ellipses=20)
    aggregate = {"median": np.median, "average": np.average}[method]
    minor, major = aggregate(np.sqrt(np.linalg.eigvalsh(cloud.cov)), axis=0)
    expected_scale = major**2 / minor
    expected_cov = cloud.cov / expected_scale**2
    expected_coef = cloud.coef * expected_scale**2

    diag = cloud.rescale(method=method, return_diagnostics=True, **measure_kwargs)

    assert diag.scale == expected_scale
    assert (diag.method, diag.measure) == (method, "legacy")
    np.testing.assert_array_equal(diag.pre_summary, [minor, major])
    np.testing.assert_array_equal(cloud.cov, expected_cov)
    np.testing.assert_array_equal(cloud.coef, expected_coef)


@pytest.mark.parametrize(
    "axes, legacy, volume",
    [((3.0, 3.0), 3.0, 3.0), ((4.0, 1.0), 16.0, 2.0)],
    ids=["isotropic", "anisotropic"],
)
def test_rescale_measures_agree_only_for_circles(axes, legacy, volume):
    """Identical ellipses give a^2/b and sqrt(ab) respectively."""
    covs = np.stack([np.diag(np.square(axes))] * 3)

    assert _cloud_from_covs(covs).rescale(measure="legacy") == pytest.approx(legacy)
    assert _cloud_from_covs(covs).rescale(measure="volume") == pytest.approx(volume)


def test_rescale_volume_3d_aggregates_radii():
    """The radii are 1, 2 and 6, whatever the axis ratios are."""
    covs = np.stack([np.diag(np.square(s)) for s in ([1, 1, 1], [1, 2, 4], [2, 9, 12])])

    median = _cloud_from_covs(covs).rescale(method="median", measure="volume")
    average = _cloud_from_covs(covs).rescale(method="average", measure="volume")

    assert median == pytest.approx(2.0)
    assert average == pytest.approx(3.0)


@pytest.mark.parametrize("dim", [2, 3, 5])
@pytest.mark.parametrize("method", ["median", "average"])
def test_rescale_volume_diagnostics_and_arrays(dim, method):
    cloud = random_cloud(np.random.default_rng(129), n_ellipses=9, dim=dim)
    cov_before = cloud.cov.copy()
    aggregate = {"median": np.median, "average": np.average}[method]

    diag = cloud.rescale(method=method, measure="volume", return_diagnostics=True)

    assert (diag.method, diag.measure) == (method, "volume")
    assert isinstance(diag.scale, float)
    assert diag.scale == pytest.approx(aggregate(_volume_radii(cov_before)))
    np.testing.assert_array_equal(diag.pre_summary, [diag.scale])
    np.testing.assert_array_equal(diag.post_summary, [1.0])
    assert aggregate(_volume_radii(cloud.cov)) == pytest.approx(1.0)
    np.testing.assert_allclose(cloud.cov, cov_before / diag.scale**2)
    np.testing.assert_allclose(
        cloud.coef, coef_from_cov(cloud.mean, cloud.cov), rtol=1e-9
    )


def test_rescale_volume_does_not_underflow():
    """det(cov) = 1e-400 is not representable, but the radius is."""
    covs = np.stack([1e-40 * np.eye(10)] * 2)
    scale = _cloud_from_covs(covs).rescale(measure="volume")
    assert scale == pytest.approx(1e-20, rel=1e-9, abs=0.0)


@pytest.mark.parametrize("measure", ["legacy", "volume"])
@pytest.mark.parametrize(
    "bad_cov",
    [[[1.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, -1.0]], [[np.nan] * 2] * 2],
    ids=["singular", "indefinite", "nan"],
)
def test_rescale_rejects_non_positive_definite(measure, bad_cov):
    """The error names the offending matrix and leaves the cloud unchanged."""
    cloud = random_cloud(np.random.default_rng(130), n_ellipses=4)
    cloud.cov[2] = bad_cov
    cov_before, coef_before = cloud.cov.copy(), cloud.coef.copy()

    with pytest.raises(ValueError, match=r"1 of 4 .* index 2"):
        cloud.rescale(measure=measure)

    np.testing.assert_array_equal(cloud.cov, cov_before)
    np.testing.assert_array_equal(cloud.coef, coef_before)


def test_rescale_volume_rejects_rank_deficient_local_covariances():
    """With k <= d neighbours, rounding can make zero eigenvalues positive."""
    X = np.random.default_rng(131).standard_normal((40, 3))
    cloud = EllipseCloud.from_local_cov(X, k=3)
    assert (np.linalg.eigvalsh(cloud.cov)[:, 0] > 0).any()

    with pytest.raises(ValueError, match=f"{cloud.n} of {cloud.n} "):
        cloud.rescale(measure="volume")


def test_rescale_legacy_accepts_any_positive_eigenvalue():
    """The relative tolerance of ``volume`` must not reject 2D legacy input."""
    covs = np.stack([np.diag([1.0, 1e-20])] * 2)

    assert _cloud_from_covs(covs).rescale() == pytest.approx(1e10)
    with pytest.raises(ValueError, match="2 of 2"):
        _cloud_from_covs(covs).rescale(measure="volume")


def test_rescale_volume_accepts_ill_conditioned_covariances():
    covs = np.stack([np.diag([1.0, 1e-12])] * 2)
    scale = _cloud_from_covs(covs).rescale(measure="volume")
    assert scale == pytest.approx(1e-3, rel=1e-9)


def test_rescale_unsupported_arguments():
    cloud = random_cloud(np.random.default_rng(132), n_ellipses=3, dim=3)
    with pytest.raises(NotImplementedError, match="measure='volume'"):
        cloud.rescale()
    with pytest.raises(NotImplementedError, match="Unknown measure 'curvature'"):
        cloud.rescale(measure="curvature")
    with pytest.raises(NotImplementedError, match="Unknown method 'max'"):
        cloud.rescale(method="max", measure="volume")
