import numpy as np
import pytest
from bezier import evaluate, fit_stroke


def test_noisy_curve_has_one_cubic_and_fixed_endpoints():
    t = np.linspace(0, 1, 61)
    expected = evaluate(np.array([(10, 15), (10, 150), (175, 145), (200, 5)]), t)
    noisy = expected.copy()
    noisy[1:-1] += np.random.default_rng(0).normal(0, 1.65, (59, 2))
    c, error = fit_stroke(noisy)
    assert c.shape == (4, 2)
    assert np.array_equal(c[[0, -1]], expected[[0, -1]])
    assert np.sqrt(np.mean(error**2)) < 2
    assert np.mean(np.linalg.norm(evaluate(c, t) - expected, axis=1)) < 5
    assert np.allclose(fit_stroke(noisy[::-1])[0][::-1], c)
    moved = noisy.copy()
    moved[27, 1] += 6
    assert not np.allclose(c[1:3], fit_stroke(moved)[0][1:3])


def test_two_or_three_points_do_not_invent_a_wobble():
    a, _b = fit_stroke([(1, 2), (2, 5)])
    assert np.allclose(np.diff(a, axis=0), [[1 / 3, 1]] * 3)
    curved, errors = fit_stroke([(0, 0), (50, 50), (100, 0)])
    assert np.max(errors) < 1e-5
    assert np.allclose(evaluate(curved, [0.5]), [[50, 50]])
    with pytest.raises(ValueError, match="duplicate"):
        fit_stroke([(0, 0), (0, 0), (1, 1)])
    with pytest.raises(ValueError, match="distinct"):
        fit_stroke([(0, 0), (5, 5), (0, 0)])


def test_exclude_isolated_outlier_never_an_endpoint():
    from bezier import reviewed_fit

    samples = [[x, 20 if x != 35 else 48] for x in range(0, 80, 5)]
    c, errors, dropped = reviewed_fit(samples)
    assert dropped == 7
    assert np.allclose(c[:, 1], 20)
    assert errors[7] == pytest.approx(28)
    assert reviewed_fit(samples, outlier=0)[2] is None


def test_rejects_self_crossing_and_collinear_reversal():
    from bezier import has_loop, reviewed_fit

    looping = np.array([[0, 0], [200, 200], [-100, 200], [100, 0]], dtype=float)
    assert has_loop(looping)
    assert has_loop(np.array([[0, 0], [200, 0], [-100, 0], [100, 0]], dtype=float))
    assert not has_loop(
        np.array([[0, 0], [100, 100], [150, -100], [250, 0]], dtype=float)
    )
    with pytest.raises(ValueError, match="Loop"):
        reviewed_fit(evaluate(looping, np.linspace(0, 1, 24)), outlier=0)


def test_piecewise_fit_preserves_tangency_and_rejects_cross_span_loops():
    from bezier import fit_run

    x = np.arange(0, 160, 3)
    spans, _ = fit_run(np.column_stack([x, 14 * np.sin(x / 20)]))
    assert len(spans) > 1
    assert np.array_equal(spans[1:, 0], spans[:-1, -1])
    a = spans[:-1, -1] - spans[:-1, -2]
    b = spans[1:, 1] - spans[1:, 0]
    assert np.allclose(a[:, 0] * b[:, 1], a[:, 1] * b[:, 0])
    assert np.all((a * b).sum(axis=1) > 0)
    with pytest.raises(ValueError, match="Loop"):
        fit_run([(0, 0), (30, 30), (5, 30), (35, 0)])
    with pytest.raises(ValueError, match="Loop"):
        fit_run([(0, 0), (30, 0), (5, 0)])


def test_curvature_is_continuous_even_with_irregular_sampling_and_noise():
    from bezier import fit_run

    x = np.r_[np.arange(0, 42, 2), np.arange(42, 114, 0.5), np.arange(114, 197, 4)]
    p = np.column_stack((x, 30 + 15 * np.sin(x / 25) + 0.15 * np.cos(2 * x)))
    spans, errors = fit_run(p)
    assert 1 < len(spans) < 18
    assert errors.max() < 1

    def curvature(s, t):
        from bezier import derivative

        v = derivative(s, t)
        a = 6 * np.diff(s, n=2, axis=0)[t]
        return (v[0] * a[1] - v[1] * a[0]) / np.linalg.norm(v) ** 3

    for i in range(1, len(spans)):
        assert curvature(spans[i - 1], 1) == pytest.approx(
            curvature(spans[i], 0), abs=1e-8
        )
