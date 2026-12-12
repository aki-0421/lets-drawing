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
