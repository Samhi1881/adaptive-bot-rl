"""Small-sample statistics for comparing agents across training seeds.

The unit of replication is the TRAINING SEED (one trained agent), not the evaluation episode.
Comparisons are paired: seed s of agent A is evaluated on the same episodes as seed s of agent B and
trained with the same seed number, so differences are taken per seed.
With n of 5-10 these tests have little power; report effect sizes and intervals, not just p-values.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats


def mean_ci(x: Sequence[float], level: float = 0.95) -> Dict[str, float]:
    """Mean, sample sd and Student-t confidence interval (NaNs dropped)."""
    a = np.asarray(x, float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n == 0:
        return dict(n=0, mean=float("nan"), sd=float("nan"), lo=float("nan"), hi=float("nan"))
    m = float(a.mean())
    if n == 1:
        return dict(n=1, mean=m, sd=float("nan"), lo=float("nan"), hi=float("nan"))
    sd = float(a.std(ddof=1))
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n))
    return dict(n=n, mean=m, sd=sd, lo=m - h, hi=m + h)


def bootstrap_ci(x: Sequence[float], level: float = 0.95, n_boot: int = 10_000, seed: int = 0) -> tuple:
    a = np.asarray(x, float)
    a = a[~np.isnan(a)]
    rng = np.random.default_rng(seed)
    means = rng.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, 1 - (1 - level) / 2))


def paired_comparison(a: Sequence[float], b: Sequence[float], level: float = 0.95) -> Dict[str, float]:
    """Paired comparison of A - B over seeds: mean difference with t-CI, paired t-test, Wilcoxon signed-rank
    (exact for small n; NaN if all differences are zero), Cohen's dz, and the fraction of seeds where A > B."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape:
        raise ValueError("paired samples must have equal length")
    keep = ~(np.isnan(x) | np.isnan(y))
    d = (x - y)[keep]
    n = len(d)
    out = dict(n=n, mean_diff=float("nan"), lo=float("nan"), hi=float("nan"), t_p=float("nan"),
               wilcoxon_p=float("nan"), cohens_dz=float("nan"), frac_a_better=float("nan"))
    if n < 2:
        return out
    ci = mean_ci(d, level)
    out.update(mean_diff=ci["mean"], lo=ci["lo"], hi=ci["hi"], frac_a_better=float(np.mean(d > 0)))
    if np.allclose(d, 0):
        out.update(t_p=1.0, wilcoxon_p=1.0, cohens_dz=0.0)
        return out
    sd = d.std(ddof=1)
    out["cohens_dz"] = float(d.mean() / sd) if sd > 0 else float("inf") * np.sign(d.mean())
    out["t_p"] = float(stats.ttest_1samp(d, 0.0).pvalue) if sd > 0 else 0.0
    try:
        out["wilcoxon_p"] = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
    except ValueError:
        pass
    return out


def holm(pvalues: Sequence[float]) -> list:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1). NaNs pass through."""
    p = np.asarray(pvalues, float)
    out = np.full(len(p), np.nan)
    idx = [i for i in np.argsort(p) if not np.isnan(p[i])]
    m, run = len(idx), 0.0
    for rank, i in enumerate(idx):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out.tolist()
