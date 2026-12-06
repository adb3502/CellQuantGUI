"""Hypothesis tests and effect sizes for comparing conditions.

Two families, each with a two-group test, an omnibus test and comparisons against a reference:

- rank-based: Mann-Whitney (two-sided); Kruskal-Wallis with Dunn's test (Dunn 1964, with the
  tie correction), Bonferroni or Holm adjusted; effect sizes rank-biserial r and epsilon-squared.
- mean-based: Welch's t test; Welch's ANOVA (Welch 1951) followed by Welch's t tests against
  the reference, Holm-adjusted (both steps allow unequal variances); effect sizes Hedges' g and
  eta-squared.

Dunnett's test (Dunnett 1955) is kept below for reference, but nothing follows Welch's ANOVA
with it: it pools the variances, and with unequal spreads its familywise error is several
times the nominal 5 %.

Where scipy has the test it is used as is. Dunn's test, Welch's ANOVA and the Dunnett
probability are written out from their published formulas: scipy has no Dunn's test or Welch's
ANOVA, and ``scipy.stats.dunnett`` integrates the multivariate t by randomised quasi-Monte Carlo
(its P values move in the third significant figure from one seed to the next). Comparisons
against one control have a one-factor correlation structure, so here the Dunnett probability
is a two-dimensional integral computed by quadrature to about 1e-12.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import special
from scipy import stats as ss

from cellquant.core.stats.descriptive import finite

# Mann-Whitney P values: exact (scipy) without ties up to this total n; with ties, exact by
# enumerating every arrangement while there are at most this many; otherwise the normal
# approximation with the tie and continuity corrections.
EXACT_MW_MAX_N = 40
PERMUTATION_MAX = 100_000

ADJUSTMENTS = ("bonferroni", "holm")


def adjust_pvalues(p, method: str) -> list[float]:
    """Bonferroni (p * m, capped at 1) or Holm's step-down adjustment over the m P values."""
    p = np.asarray(p, dtype=float)
    m = p.size
    if m == 0:
        return []
    if method == "bonferroni":
        return [float(v) for v in np.minimum(1.0, p * m)]
    if method == "holm":
        order = np.argsort(p, kind="stable")
        adj = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * p[i]))
            adj[i] = running
        return [float(v) for v in adj]
    raise ValueError(f"Unknown adjustment {method}")


def has_ties(*samples) -> bool:
    allv = np.concatenate([np.asarray(s, dtype=float) for s in samples])
    return np.unique(allv).size < allv.size


# ── Two groups ──────────────────────────────────────────────────────


def rank_biserial(x, ref) -> float | None:
    """r = 2 U / (n1 n2) - 1, with U counting pairs where x is above the reference (ties 1/2).
    Positive when x tends to be higher than the reference; -1 to 1."""
    x, ref = finite(x), finite(ref)
    if not x.size or not ref.size:
        return None
    r = ss.rankdata(np.concatenate([x, ref]))
    u = r[: x.size].sum() - x.size * (x.size + 1) / 2
    return float(2 * u / (x.size * ref.size) - 1)


def hedges_g(x, ref) -> float | None:
    """Standardised mean difference (x - reference) over the pooled SD, times the exact
    small-sample correction J(df) = Gamma(df/2) / (sqrt(df/2) Gamma((df-1)/2)) (Hedges 1981)."""
    x, ref = finite(x), finite(ref)
    n1, n2 = x.size, ref.size
    if n1 < 2 or n2 < 2:
        return None
    df = n1 + n2 - 2
    sp = math.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * ref.var(ddof=1)) / df)
    if sp == 0:
        return None
    j = math.exp(special.gammaln(df / 2) - 0.5 * math.log(df / 2) - special.gammaln((df - 1) / 2))
    return float(j * (x.mean() - ref.mean()) / sp)


def _u_statistic(a, b, axis=-1):
    allv = np.concatenate([a, b], axis=axis)
    r = ss.rankdata(allv, axis=axis)
    n1 = a.shape[axis]
    return np.take(r, np.arange(n1), axis=axis).sum(axis=axis) - n1 * (n1 + 1) / 2


def mann_whitney(x, ref) -> dict:
    """Two-sided Mann-Whitney test of x against the reference.

    Returns U (for x), P, how P was computed, the smallest P these group sizes can give (exact
    methods only) and the rank-biserial r.
    """
    x, ref = finite(x), finite(ref)
    n1, n2 = x.size, ref.size
    out = {"statistic_name": "U", "statistic": None, "df": None, "p": None, "method": None,
           "smallest_p": None, "effect_name": "rank-biserial r", "effect": rank_biserial(x, ref)}
    if n1 == 0 or n2 == 0:
        return out
    ties = has_ties(x, ref)
    combos = math.comb(n1 + n2, n1)
    if not ties and n1 + n2 <= EXACT_MW_MAX_N:
        res = ss.mannwhitneyu(x, ref, alternative="two-sided", method="exact")
        out.update(statistic=float(res.statistic), p=float(res.pvalue), method="exact",
                   smallest_p=min(1.0, 2.0 / combos))
    elif ties and combos <= PERMUTATION_MAX:
        res = ss.permutation_test((x, ref), _u_statistic, permutation_type="independent",
                                  vectorized=True, n_resamples=np.inf, alternative="two-sided")
        null = np.asarray(res.null_distribution)
        tail = min(np.mean(null <= null.min()), np.mean(null >= null.max()))
        out.update(statistic=float(res.statistic), p=float(min(1.0, res.pvalue)),
                   method="exact (every arrangement of the tied values)", smallest_p=float(min(1.0, 2 * tail)))
    else:
        res = ss.mannwhitneyu(x, ref, alternative="two-sided", method="asymptotic", use_continuity=True)
        out.update(statistic=float(res.statistic), p=float(res.pvalue),
                   method="normal approximation with tie and continuity corrections")
    return out


def welch_t(x, ref) -> dict:
    """Welch's unequal-variance t test (two-sided) of x against the reference, with Hedges' g."""
    x, ref = finite(x), finite(ref)
    out = {"statistic_name": "t", "statistic": None, "df": None, "p": None, "method": "Welch-Satterthwaite df",
           "smallest_p": None, "effect_name": "Hedges' g", "effect": hedges_g(x, ref)}
    if x.size < 2 or ref.size < 2:
        return out
    if x.var(ddof=1) == 0 and ref.var(ddof=1) == 0:
        return out
    res = ss.ttest_ind(x, ref, equal_var=False)
    out.update(statistic=float(res.statistic), df=float(res.df), p=float(res.pvalue))
    return out


# ── More than two groups: rank-based ────────────────────────────────


def _kw_h(sizes_in_rank_order) -> float:
    """H for groups occupying consecutive blocks of ranks 1..N without ties."""
    n = sum(sizes_in_rank_order)
    s, start = 0.0, 0
    for size in sizes_in_rank_order:
        rsum = size * (2 * start + size + 1) / 2
        s += rsum * rsum / size
        start += size
    return 12.0 / (n * (n + 1)) * s - 3 * (n + 1)


def kruskal_wallis(groups) -> dict:
    """Kruskal-Wallis H (tie-corrected, chi-square P) with epsilon-squared = H / (N - 1)
    (Tomczak & Tomczak 2014). For small samples, the smallest P these group sizes can give."""
    gs = [finite(g) for g in groups]
    n = sum(g.size for g in gs)
    out = {"statistic_name": "H", "statistic": None, "df": len(gs) - 1, "p": None,
           "effect_name": "epsilon-squared", "effect": None, "smallest_p": None,
           "method": "chi-square approximation, tie-corrected"}
    if len(gs) < 2 or any(g.size == 0 for g in gs) or np.unique(np.concatenate(gs)).size < 2:
        return out
    res = ss.kruskal(*gs)
    out.update(statistic=float(res.statistic), p=float(res.pvalue), effect=float(res.statistic / (n - 1)))
    if n <= 60 and len(gs) <= 7:
        sizes = [g.size for g in gs]
        hmax = max(_kw_h(p) for p in set(itertools.permutations(sizes)))
        out["smallest_p"] = float(ss.chi2.sf(hmax, len(gs) - 1))
    return out


def dunn_vs_reference(groups, ref: int, adjust: str) -> list[dict]:
    """Dunn's test of every group against groups[ref], ranks pooled over all groups:
    z = (mean rank_i - mean rank_ref) / sqrt((N(N+1)/12 - sum(t^3 - t)/(12(N-1))) (1/n_i + 1/n_ref)),
    P = 2 (1 - Phi(|z|)), adjusted over the k - 1 comparisons."""
    gs = [finite(g) for g in groups]
    allv = np.concatenate(gs)
    n = allv.size
    ranks = ss.rankdata(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = float(np.sum(counts.astype(float) ** 3 - counts))
    var = n * (n + 1) / 12.0 - tie / (12.0 * (n - 1))
    bounds = np.cumsum([0] + [g.size for g in gs])
    mean_rank = [ranks[bounds[i]:bounds[i + 1]].mean() for i in range(len(gs))]
    rows = []
    for i, g in enumerate(gs):
        if i == ref:
            continue
        se = math.sqrt(var * (1.0 / g.size + 1.0 / gs[ref].size))
        z = (mean_rank[i] - mean_rank[ref]) / se if se > 0 else 0.0
        rows.append({"index": i, "statistic_name": "z", "statistic": float(z), "df": None,
                     "p": float(2 * ss.norm.sf(abs(z)))})
    for row, pa in zip(rows, adjust_pvalues([r["p"] for r in rows], adjust)):
        row["p_adjusted"] = pa
    return rows


# ── More than two groups: mean-based ────────────────────────────────


def welch_anova(groups) -> dict:
    """Welch's heteroscedastic one-way ANOVA (Welch 1951), with eta-squared from the ordinary
    sums of squares (between / total)."""
    gs = [finite(g) for g in groups]
    out = {"statistic_name": "F", "statistic": None, "df": None, "df2": None, "p": None,
           "effect_name": "eta-squared", "effect": None, "method": "Welch's F, Satterthwaite df", "smallest_p": None}
    k = len(gs)
    if k < 2 or any(g.size < 2 for g in gs):
        return out
    allv = np.concatenate(gs)
    sst = float(((allv - allv.mean()) ** 2).sum())
    if sst > 0:
        ssb = float(sum(g.size * (g.mean() - allv.mean()) ** 2 for g in gs))
        out["effect"] = ssb / sst
    var = np.array([g.var(ddof=1) for g in gs])
    if np.any(var == 0):
        return out
    n = np.array([g.size for g in gs], dtype=float)
    m = np.array([g.mean() for g in gs])
    w = n / var
    wsum = w.sum()
    mw = (w * m).sum() / wsum
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = ((1 - w / wsum) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k * k - 1) * tmp
    f = a / b
    df2 = (k * k - 1) / (3 * tmp)
    out.update(statistic=float(f), df=float(k - 1), df2=float(df2), p=float(ss.f.sf(f, k - 1, df2)))
    return out


# Composite Gauss-Legendre rules (16 nodes a panel): 60 panels on [-9, 9] for the inner (standard
# normal) integral, 24 between the extreme quantiles of s for the outer one. Against rules four
# times finer the Dunnett P values agree to about 1e-12 relative (tests/test_stats_engine.py).
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_PANELS = np.linspace(-9.0, 9.0, 61)
_Z = np.concatenate([(b - a) / 2 * _GL_X + (a + b) / 2 for a, b in zip(_PANELS[:-1], _PANELS[1:])])
_ZW = np.concatenate([(b - a) / 2 * _GL_W for a, b in zip(_PANELS[:-1], _PANELS[1:])]) * ss.norm.pdf(_Z)


def _max_abs_normal_cdf(x, lam: np.ndarray) -> np.ndarray:
    """P(max_i |Z_i| < x) for standard normals with corr(Z_i, Z_j) = lam_i lam_j, at each x:
    the integral over z of phi(z) prod_i [Phi((x - lam_i z)/s_i) - Phi((-x - lam_i z)/s_i)],
    s_i = sqrt(1 - lam_i^2) (Dunnett 1955), by composite Gauss-Legendre on [-9, 9]."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    s = np.sqrt(1 - lam ** 2)
    zl = (np.outer(_Z, lam) / s)[None]
    out = np.empty(x.size)
    for i in range(0, x.size, 32):
        xs = x[i:i + 32, None, None] / s
        inner = special.ndtr(xs - zl) - special.ndtr(-xs - zl)
        out[i:i + 32] = np.prod(inner, axis=2) @ _ZW
    return np.clip(np.where(x > 0, out, 0.0), 0.0, 1.0)


_SX, _SW = _GL_X, _GL_W


def dunnett_cdf(c: float, lam, nu: float) -> float:
    """P(max_i |T_i| < c) for the Dunnett multivariate t with nu df and corr lam_i lam_j: the
    normal probability at c * s, averaged over the density of s = sqrt(chi-square(nu) / nu)
    between its 1e-16 and 1 - 1e-16 quantiles (composite Gauss-Legendre, 24 panels)."""
    lam = np.asarray(lam, dtype=float)
    if not math.isfinite(nu) or nu > 1e7:
        return float(_max_abs_normal_cdf(c, lam)[0])
    lo = math.sqrt(ss.chi2.ppf(1e-16, nu) / nu)
    hi = math.sqrt(ss.chi2.isf(1e-16, nu) / nu)
    edges = np.linspace(lo, hi, 25)
    sn = np.concatenate([(b - a) / 2 * _SX + (a + b) / 2 for a, b in zip(edges[:-1], edges[1:])])
    sw = np.concatenate([(b - a) / 2 * _SW for a, b in zip(edges[:-1], edges[1:])])
    dens = ss.chi2.pdf(nu * sn ** 2, nu) * 2 * nu * sn
    val = float((sw * dens) @ _max_abs_normal_cdf(c * sn, lam))
    return min(1.0, max(0.0, val))


def dunnett_vs_reference(groups, ref: int) -> list[dict]:
    """Dunnett's many-to-one comparisons, two-sided: t_i = (mean_i - mean_ref) /
    (s sqrt(1/n_i + 1/n_ref)), s^2 the pooled within-group variance on N - k df; the adjusted P
    is P(max_j |T_j| >= |t_i|) under the joint distribution of all k - 1 statistics."""
    gs = [finite(g) for g in groups]
    k = len(gs)
    n = np.array([g.size for g in gs], dtype=float)
    nu = float(n.sum() - k)
    if k < 2 or nu <= 0 or any(g.size < 1 for g in gs):
        return []
    s2 = sum(float(((g - g.mean()) ** 2).sum()) for g in gs) / nu
    others = [i for i in range(k) if i != ref]
    lam = np.sqrt(n[others] / (n[others] + n[ref]))
    rows = []
    for i in others:
        se = math.sqrt(s2 * (1 / n[i] + 1 / n[ref]))
        t = (gs[i].mean() - gs[ref].mean()) / se if se > 0 else float("nan")
        p = float("nan")
        if math.isfinite(t):
            # The adjusted P lies between the single comparison's P and k - 1 times it. 1 - CDF
            # settles at the quadrature's error floor (about 1e-12) in the far tail, so it is
            # judged on the single P: below 1e-10 the Bonferroni bound (exact to within the
            # factor k - 1, and conservative) is reported instead of that artefact.
            single = float(2.0 * ss.t.sf(abs(t), nu))
            bound = len(others) * single
            p = min(1.0, bound) if bound < 1e-10 else min(max(1.0 - dunnett_cdf(abs(t), lam, nu), single), 1.0)
        rows.append({"index": i, "statistic_name": "t", "statistic": float(t), "df": nu,
                     "p": None, "p_adjusted": float(p) if math.isfinite(p) else None})
    return rows
