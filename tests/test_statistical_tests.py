import numpy as np
import pytest
from scipy import stats

from evaluation.statistical_tests import bootstrap_ci, holm, mean_ci, paired_comparison


def test_mean_ci_matches_hand_computation():
    r = mean_ci([1.0, 2.0, 3.0, 4.0])
    h = stats.t.ppf(0.975, 3) * np.std([1, 2, 3, 4], ddof=1) / 2
    assert r["mean"] == 2.5 and r["lo"] == pytest.approx(2.5 - h) and r["hi"] == pytest.approx(2.5 + h)
    assert mean_ci([float("nan"), 3.0, 5.0])["n"] == 2
    assert np.isnan(mean_ci([1.0])["lo"]) and mean_ci([])["n"] == 0


def test_paired_comparison_detects_a_clear_difference_and_is_antisymmetric():
    a = [5.1, 5.3, 4.9, 5.2, 5.0, 5.4]
    b = [4.0, 4.2, 3.9, 4.1, 4.0, 4.2]
    r, rr = paired_comparison(a, b), paired_comparison(b, a)
    assert r["mean_diff"] == pytest.approx(-rr["mean_diff"]) and r["mean_diff"] > 1
    assert r["t_p"] < 0.001 and r["wilcoxon_p"] == pytest.approx(0.03125)    # exact two-sided, n=6, all positive
    assert r["frac_a_better"] == 1.0 and r["lo"] > 0 and r["cohens_dz"] > 1


def test_paired_comparison_no_difference_and_edge_cases():
    same = paired_comparison([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert same["mean_diff"] == 0 and same["t_p"] == 1.0 and same["wilcoxon_p"] == 1.0
    noisy = paired_comparison([1.0, 3.0, 2.0, 4.0], [2.0, 2.0, 3.0, 3.0])
    assert noisy["t_p"] > 0.5
    assert np.isnan(paired_comparison([1.0], [2.0])["t_p"])
    assert paired_comparison([1.0, float("nan"), 3.0], [0.0, 1.0, 1.0])["n"] == 2
    with pytest.raises(ValueError):
        paired_comparison([1, 2], [1])


def test_holm_known_values_and_monotone():
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])         # hand-computed: sorted .005,.01,.03,.04 x 4,3,2,1
    assert np.isnan(holm([0.01, float("nan")])[1]) and holm([0.01, float("nan")])[0] == pytest.approx(0.01)
    assert all(0 <= v <= 1 for v in holm([0.9, 0.8, 0.7]))


def test_bootstrap_ci_brackets_the_mean_and_is_seeded():
    x = [1, 2, 3, 4, 5, 6]
    lo, hi = bootstrap_ci(x, seed=1)
    assert lo < 3.5 < hi and (lo, hi) == bootstrap_ci(x, seed=1)
