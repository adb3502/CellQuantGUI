"""The statistics engine (cellquant.core.stats): every number checked against scipy called
directly, or against the published formula written out again here, independently of the code
under test. These are the numbers people publish."""
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as ss

from cellquant.core.stats import Measurement, compare_conditions, select_cells
from cellquant.core.stats.inference import (
    adjust_pvalues, dunn_vs_reference, dunnett_cdf, dunnett_vs_reference, hedges_g, kruskal_wallis, mann_whitney,
    rank_biserial, welch_anova, welch_t,
)
from cellquant.core.stats.selection import SelectionError
from cellquant.core.stats.tables import LEVEL_SHEET, SUMMARY_SHEET, statistics_csv_frame, statistics_sheets

REL = 1e-9
CONTRACT = Path(__file__).resolve().parents[1] / "frontend" / "src" / "lib" / "components" / "charts" / "figure" / "stats-contract.json"


def close(a, b, rel=REL):
    return a == pytest.approx(b, rel=rel, abs=1e-300)


def rng_groups(seed, spec, ties=False):
    r = np.random.default_rng(seed)
    out = []
    for mean, n in spec:
        v = r.lognormal(mean, 0.5, n) * 1000
        out.append(np.round(v, -2) if ties else v)
    return out


# ── Two groups ──────────────────────────────────────────────────────


@pytest.mark.parametrize("seed,n1,n2,ties", [(1, 40, 55, False), (2, 300, 170, True), (3, 12, 41, True)])
def test_mann_whitney_large_is_scipys_asymptotic_test(seed, n1, n2, ties):
    x, ref = rng_groups(seed, [(0.2, n1), (0.0, n2)], ties=ties)
    got = mann_whitney(x, ref)
    want = ss.mannwhitneyu(x, ref, alternative="two-sided", method="asymptotic", use_continuity=True)
    assert got["method"].startswith("normal approximation")
    assert close(got["statistic"], want.statistic) and close(got["p"], want.pvalue)


def test_mann_whitney_small_without_ties_is_exact():
    x, ref = [1.5, 3.2, 8.8, 9.1], [0.2, 0.9, 1.1, 2.7, 4.0]
    got = mann_whitney(x, ref)
    want = ss.mannwhitneyu(x, ref, alternative="two-sided", method="exact")
    assert got["method"] == "exact" and close(got["p"], want.pvalue)
    assert close(got["smallest_p"], 2 / math.comb(9, 4))


def test_mann_whitney_three_fields_against_three_cannot_go_below_one_tenth():
    got = mann_whitney([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    assert close(got["smallest_p"], 0.1) and close(got["p"], 0.1)


def test_mann_whitney_small_with_ties_enumerates_every_arrangement():
    x, ref = [2.0, 3.0, 3.0, 5.0, 7.0], [1.0, 2.0, 2.0, 3.0]
    got = mann_whitney(x, ref)
    # By hand: every way to choose which 5 of the 9 pooled values are "x", U of each, two-sided.
    pooled = np.array(x + ref)
    ranks = ss.rankdata(pooled)
    obs = ranks[:5].sum() - 15
    us = np.array([ranks[list(c)].sum() - 15 for c in itertools.combinations(range(9), 5)])
    p = min(1.0, 2 * min(np.mean(us <= obs + 1e-12), np.mean(us >= obs - 1e-12)))
    assert got["method"].startswith("exact") and close(got["statistic"], obs) and close(got["p"], p)
    assert close(got["smallest_p"], 2 * min(np.mean(us <= us.min()), np.mean(us >= us.max())))


def test_rank_biserial_and_hedges_g_by_hand():
    x, ref = [3.0, 4.0, 6.0, 9.0], [1.0, 2.0, 4.0]
    pairs = sum((a > b) + 0.5 * (a == b) for a in x for b in ref)
    assert close(rank_biserial(x, ref), 2 * pairs / 12 - 1)
    n1, n2 = 4, 3
    sp = math.sqrt(((n1 - 1) * np.var(x, ddof=1) + (n2 - 1) * np.var(ref, ddof=1)) / (n1 + n2 - 2))
    df = n1 + n2 - 2
    j = math.gamma(df / 2) / (math.sqrt(df / 2) * math.gamma((df - 1) / 2))
    assert close(hedges_g(x, ref), j * (np.mean(x) - np.mean(ref)) / sp)
    assert abs(j - (1 - 3 / (4 * df - 1))) < 0.01  # the familiar approximation, for orientation


@pytest.mark.parametrize("seed,n1,n2", [(4, 3, 3), (5, 7, 30), (6, 250, 90)])
def test_welch_t_is_scipys(seed, n1, n2):
    x, ref = rng_groups(seed, [(0.3, n1), (0.0, n2)])
    got = welch_t(x, ref)
    want = ss.ttest_ind(x, ref, equal_var=False)
    assert close(got["statistic"], want.statistic) and close(got["p"], want.pvalue) and close(got["df"], want.df)


# ── More than two groups ────────────────────────────────────────────


def test_kruskal_wallis_matches_scipy_and_published_values():
    # The values the figure's own implementation was checked against (scipy.stats.kruskal).
    a = kruskal_wallis([[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]])
    assert a["statistic"] == pytest.approx(0.272727, abs=1e-6) and a["p"] == pytest.approx(0.601508, abs=1e-6)
    c = kruskal_wallis([[1, 2, 2, 3, 10, 11], [5, 5, 6, 7, 20, 21, 22], [30, 31, 33, 30, 40]])
    assert c["statistic"] == pytest.approx(12.136153, abs=1e-6) and c["p"] == pytest.approx(0.0023156, abs=1e-7)
    assert close(c["effect"], c["statistic"] / 17)
    for seed, k in [(7, 4), (8, 6)]:
        gs = rng_groups(seed, [(0.1 * i, 20 + 7 * i) for i in range(k)], ties=True)
        want = ss.kruskal(*gs)
        got = kruskal_wallis(gs)
        assert close(got["statistic"], want.statistic) and close(got["p"], want.pvalue)


def test_kruskal_wallis_smallest_p_for_three_fields_each():
    got = kruskal_wallis([[1.0, 2, 3], [4.0, 5, 6], [7.0, 8, 9], [10.0, 11, 12]])
    assert close(got["p"], got["smallest_p"])  # perfectly separated groups give the floor


def dunn_by_hand(groups, ref, method):
    """Dunn (1964) with the tie correction, written out from the paper's formula."""
    pooled = [v for g in groups for v in g]
    n = len(pooled)
    ranks = ss.rankdata(pooled)
    tie = sum(t ** 3 - t for t in pd.Series(pooled).value_counts())
    rbar, i0 = [], 0
    for g in groups:
        rbar.append(sum(ranks[i0:i0 + len(g)]) / len(g))
        i0 += len(g)
    out = []
    for i, g in enumerate(groups):
        if i == ref:
            continue
        sigma = math.sqrt((n * (n + 1) / 12 - tie / (12 * (n - 1))) * (1 / len(g) + 1 / len(groups[ref])))
        z = (rbar[i] - rbar[ref]) / sigma
        out.append((z, math.erfc(abs(z) / math.sqrt(2))))
    m = len(out)
    if method == "bonferroni":
        return [(z, min(1, p * m)) for z, p in out]
    order = sorted(range(m), key=lambda i: out[i][1])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r) * out[i][1]))
        adj[i] = run
    return [(out[i][0], adj[i]) for i in range(m)]


@pytest.mark.parametrize("seed,k,ties,method", [(9, 4, True, "bonferroni"), (10, 6, True, "holm"), (11, 4, False, "holm")])
def test_dunn_matches_the_published_formula(seed, k, ties, method):
    gs = rng_groups(seed, [(0.15 * i, 15 + 11 * i) for i in range(k)], ties=ties)
    got = dunn_vs_reference(gs, 0, method)
    want = dunn_by_hand([list(g) for g in gs], 0, method)
    for g, (z, p) in zip(got, want):
        assert close(g["statistic"], z) and close(g["p_adjusted"], p)


def test_dunn_with_two_groups_is_kruskal_wallis():
    g = [[1, 3, 5, 7, 9, 9], [2, 4, 6, 8, 10, 12, 12]]
    (d,) = dunn_vs_reference(g, 0, "bonferroni")
    kw = ss.kruskal(*g)
    assert close(d["statistic"] ** 2, kw.statistic) and close(d["p"], kw.pvalue)


def test_holm_and_bonferroni():
    p = [0.01, 0.04, 0.03, 0.2]
    assert adjust_pvalues(p, "bonferroni") == pytest.approx([0.04, 0.16, 0.12, 0.8])
    assert adjust_pvalues(p, "holm") == pytest.approx([0.04, 0.09, 0.09, 0.2])


def welch_anova_by_hand(groups):
    k = len(groups)
    n = np.array([len(g) for g in groups], float)
    m = np.array([np.mean(g) for g in groups])
    w = n / np.array([np.var(g, ddof=1) for g in groups])
    mw = np.sum(w * m) / np.sum(w)
    lam = 3 * np.sum((1 - w / w.sum()) ** 2 / (n - 1)) / (k * k - 1)
    f = np.sum(w * (m - mw) ** 2) / (k - 1) / (1 + 2 * (k - 2) * lam / 3)
    return f, 1 / lam, ss.f.sf(f, k - 1, 1 / lam)


@pytest.mark.parametrize("seed,k", [(12, 3), (13, 4), (14, 6)])
def test_welch_anova_by_hand(seed, k):
    gs = rng_groups(seed, [(0.1 * i, 6 + 5 * i) for i in range(k)])
    got = welch_anova(gs)
    f, df2, p = welch_anova_by_hand(gs)
    assert close(got["statistic"], f) and close(got["df2"], df2) and close(got["p"], p)


def test_welch_anova_with_two_groups_is_welchs_t():
    x, ref = rng_groups(15, [(0.4, 9), (0.0, 14)])
    got = welch_anova([x, ref])
    t = ss.ttest_ind(x, ref, equal_var=False)
    assert close(got["statistic"], t.statistic ** 2) and close(got["df2"], t.df) and close(got["p"], t.pvalue)


# ── Dunnett ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("seed,n1,n0", [(16, 6, 6), (17, 40, 500), (18, 3, 3), (19, 2, 5)])
def test_dunnett_with_one_comparison_is_the_pooled_t_test(seed, n1, n0):
    x, ref = rng_groups(seed, [(0.4, n1), (0.0, n0)])
    (d,) = dunnett_vs_reference([ref, x], 0)
    want = ss.ttest_ind(x, ref, equal_var=True)
    # P = 1 - (a probability near 1): about 1e-14 absolute, so 1e-9 relative down to P near 1e-5.
    assert close(d["statistic"], want.statistic)
    assert abs(d["p_adjusted"] - want.pvalue) <= max(1e-9 * want.pvalue, 1e-13)


def test_dunnett_never_reports_zero_and_stays_within_its_bounds():
    # Huge differences: 1 - CDF has no digits left, so the Bonferroni bound is reported, never 0.
    gs = rng_groups(30, [(0, 200), (0.05, 200), (3, 200), (-3, 200)])
    rows = dunnett_vs_reference(gs, 0)
    nu = sum(g.size for g in gs) - len(gs)
    s2 = sum(((g - g.mean()) ** 2).sum() for g in gs) / nu
    for d, g in zip(rows, gs[1:]):
        t = (g.mean() - gs[0].mean()) / math.sqrt(s2 * (1 / g.size + 1 / gs[0].size))
        single = 2 * ss.t.sf(abs(t), nu)  # the same comparison, unadjusted, on the pooled variance
        assert 0 < d["p_adjusted"] <= 1
        assert single * (1 - 1e-9) <= d["p_adjusted"] <= 3 * single * (1 + 1e-9)


def test_dunnett_far_tail_reports_the_bonferroni_bound_not_the_quadrature_floor():
    """With very large t, 1 - CDF settles at the quadrature's error floor (about 1.2e-12, the
    same for every comparison). Below 1e-10 the Bonferroni bound from the single P is used."""
    r = np.random.default_rng(31)
    gs = [r.normal(0, 1, 2000), r.normal(0.5, 1, 2000), r.normal(0.6, 1, 2000)]
    rows = dunnett_vs_reference(gs, 0)
    nu = sum(g.size for g in gs) - len(gs)
    s2 = sum(((g - g.mean()) ** 2).sum() for g in gs) / nu
    for d, g in zip(rows, gs[1:]):
        t = (g.mean() - gs[0].mean()) / math.sqrt(s2 * (1 / g.size + 1 / gs[0].size))
        assert close(d["p_adjusted"], min(1.0, 2 * 2 * ss.t.sf(abs(t), nu)))
    assert rows[0]["p_adjusted"] != rows[1]["p_adjusted"]


def test_dunnett_published_critical_values():
    # Dunnett (1964) two-sided 5% critical values for equal n and infinite df: 2.21 (2 treatments),
    # 2.35 (3), 2.44 (4); tables give them to 2 decimals.
    for k, c in [(2, 2.212), (3, 2.349), (4, 2.442)]:
        assert 1 - dunnett_cdf(c, [math.sqrt(0.5)] * k, math.inf) == pytest.approx(0.05, abs=6e-4)
    # And for 10 df, 2 treatments: 2.57.
    assert 1 - dunnett_cdf(2.57, [math.sqrt(0.5)] * 2, 10) == pytest.approx(0.05, abs=1e-3)


@pytest.mark.parametrize("seed,spec", [(20, [(0, 5), (0.5, 7), (1, 4), (1.5, 9)]),
                                        (21, [(0, 30), (0.1, 25), (0.2, 40), (0.15, 20), (0.3, 5), (0, 30)])])
def test_dunnett_agrees_with_scipy_within_its_monte_carlo_error(seed, spec):
    gs = rng_groups(seed, [(m / 4, n) for m, n in spec])
    got = [d["p_adjusted"] for d in dunnett_vs_reference(gs, 0)]
    want = ss.dunnett(*gs[1:], control=gs[0], rng=np.random.default_rng(0)).pvalue
    assert got == pytest.approx(list(want), rel=5e-3, abs=2e-5)


def test_dunnett_quadrature_has_converged():
    from cellquant.core.stats import inference as inf

    lam = np.array([0.99, 0.6, 0.3])
    base = dunnett_cdf(2.6, lam, 25)
    # A rule four times finer gives the same probability.
    x, w = np.polynomial.legendre.leggauss(16)
    e = np.linspace(-9, 9, 241)
    z = np.concatenate([(b - a) / 2 * x + (a + b) / 2 for a, b in zip(e[:-1], e[1:])])
    zw = np.concatenate([(b - a) / 2 * w for a, b in zip(e[:-1], e[1:])]) * ss.norm.pdf(z)
    old = inf._Z, inf._ZW
    try:
        inf._Z, inf._ZW = z, zw
        fine = dunnett_cdf(2.6, lam, 25)
    finally:
        inf._Z, inf._ZW = old
    assert abs((1 - base) - (1 - fine)) < 1e-12


# ── Selection: the cells the figure draws ───────────────────────────


def results_frame():
    return pd.DataFrame({
        "Condition": ["DMSO", "DMSO", "DMSO", "FCCP", "FCCP", "FCCP", None, "FCCP"],
        "ImageSet": ["s1", "s1", "s2", "s1", "s2", "s2", "s3", "s3"],
        "CellID": [1, 2, 3, 1, 2, 3, 1, 4],
        "Mito_CTCF": [5.0, 0.0, -2.0, np.nan, 8.0, 3.0, 4.0, 6.0],
        "Red_CTCF": [2.0, 1.0, 0.0, 3.0, -1.0, 4.0, 1.0, 5.0],
        "Green_CTCF": [1.0, 0.0, 2.0, 2.0, 1.0, 4.0, 1.0, 0.5],
        "is_outlier_Mito": [True, False, False, False, False, True, False, False],
    })


def test_selection_rules():
    df = results_frame()
    m = Measurement(column="Mito_CTCF")
    # Every finite value; flags never remove a cell; no condition, no cell.
    assert select_cells(df, m)["row"].tolist() == [0, 1, 2, 4, 5, 7]
    assert select_cells(df, m, exclude_zeros=True)["row"].tolist() == [0, 2, 4, 5, 7]
    assert select_cells(df, m, positive_only=True)["row"].tolist() == [0, 4, 5, 7]
    ratio = select_cells(df, Measurement(numerator="Red_CTCF", denominator="Green_CTCF"))
    assert ratio["row"].tolist() == [0, 3, 5, 7] and ratio["value"].tolist() == [2.0, 1.5, 1.0, 10.0]
    with pytest.raises(SelectionError):
        select_cells(df, Measurement(column="Nope"))


# ── compare_conditions ──────────────────────────────────────────────


def synthetic(conditions, fields, cells_per_field, seed=0, replicate=False):
    r = np.random.default_rng(seed)
    rows = []
    for ci, c in enumerate(conditions):
        for f in range(fields):
            shift = r.normal(0, 0.25)
            for k in range(cells_per_field + (f * 3) % 5):
                row = {"Condition": c, "ImageSet": f"s{f + 1}", "CellID": k, "X_CTCF": float(np.exp(r.normal(7 + 0.2 * ci + shift, 0.4)))}
                if replicate:
                    row["Replicate"] = f"exp{f % 2 + 1}"
                rows.append(row)
    return pd.DataFrame(rows)


def run(df, **kw):
    return compare_conditions(select_cells(df, Measurement(column="X_CTCF")), **kw)


@pytest.mark.parametrize("k", [2, 4, 6])
def test_compare_conditions_every_level_against_direct_calls(k):
    names = ["DMSO", "A", "B", "C", "D", "E"][:k]
    df = synthetic(names, 4, 25, seed=k)
    res = run(df, order=names, reference="DMSO")
    cells = {c: df.loc[df.Condition == c, "X_CTCF"].to_numpy() for c in names}
    fields = {c: df[df.Condition == c].groupby("ImageSet", sort=False)["X_CTCF"].median().to_numpy() for c in names}
    for level, data in (("cells", cells), ("fields", fields)):
        np_res = res["levels"][level]["nonparametric"]
        pa_res = res["levels"][level]["parametric"]
        if k == 2:
            (c,) = np_res["comparisons"]
            assert close(c["p_adjusted"], mann_whitney(data["A"], data["DMSO"])["p"])
            (c,) = pa_res["comparisons"]
            assert close(c["p_adjusted"], ss.ttest_ind(data["A"], data["DMSO"], equal_var=False).pvalue)
        else:
            assert close(np_res["omnibus"]["p"], ss.kruskal(*[data[c] for c in names]).pvalue)
            want = dunn_by_hand([list(data[c]) for c in names], 0, "bonferroni")
            assert [c["condition"] for c in np_res["comparisons"]] == names[1:]
            for c, (_, p) in zip(np_res["comparisons"], want):
                assert close(c["p_adjusted"], p)
            assert close(pa_res["omnibus"]["p"], welch_anova_by_hand([data[c] for c in names])[2])
    s = res["summary"][0]
    assert s["n_cells"] == len(cells["DMSO"]) and s["n_fields"] == 4
    assert close(s["cells"]["sem"], ss.sem(cells["DMSO"])) and close(s["fields"]["mean"], fields["DMSO"].mean())
    lo, hi = ss.t.interval(0.95, len(cells["DMSO"]) - 1, loc=cells["DMSO"].mean(), scale=ss.sem(cells["DMSO"]))
    assert close(s["cells"]["ci95_low"], lo) and close(s["cells"]["ci95_high"], hi)
    assert res["levels"]["cells"]["default"] == "nonparametric" and res["levels"]["fields"]["default"] == "parametric"
    assert "pseudoreplication" in res["caution"] and not res["has_replicates"]


def test_welch_anova_is_followed_by_holm_adjusted_welch_t_tests():
    """After Welch's ANOVA each condition is compared with the reference by Welch's t test,
    Holm-adjusted over the k - 1 comparisons: both steps allow unequal variances."""
    names = ["DMSO", "A", "B", "C"]
    df = synthetic(names, 4, 12, seed=21)
    res = run(df, order=names, reference="DMSO")["levels"]["fields"]["parametric"]
    fields = {c: df[df.Condition == c].groupby("ImageSet", sort=False)["X_CTCF"].median().to_numpy() for c in names}
    raw = [ss.ttest_ind(fields[c], fields["DMSO"], equal_var=False).pvalue for c in names[1:]]
    assert res["omnibus"]["test"] == "Welch's ANOVA"
    assert res["pairwise_test"] == "Welch's t tests against DMSO, Holm-adjusted"
    assert res["adjustment"] == "Holm"
    for c, p, pa in zip(res["comparisons"], raw, adjust_pvalues(raw, "holm")):
        assert c["test"] == "Welch's t test" and c["adjustment"] == "Holm"
        assert close(c["p"], p) and close(c["p_adjusted"], pa)
        assert c["effect_name"] == "Hedges' g"


def test_welch_comparisons_keep_familywise_error_near_5_percent_with_unequal_variances():
    """All true means equal; the reference and C have 12 fields with SD 1, B has 3 fields with
    SD 4. Pooled-variance Dunnett gave a familywise error of about 0.37 here; Welch t tests with
    Holm must stay near the nominal 5 %."""
    from cellquant.core.stats.compare import level_result

    r = np.random.default_rng(2026)
    runs, hits = 3000, 0
    for _ in range(runs):
        g = {"R": r.normal(0, 1, 12), "B": r.normal(0, 4, 3), "C": r.normal(0, 1, 12)}
        res = level_result(g, ["R", "B", "C"], "R", "parametric", "bonferroni", "fields")
        hits += any(c["p_adjusted"] is not None and c["p_adjusted"] < 0.05 for c in res["comparisons"])
    fwer = hits / runs
    assert 0.025 < fwer < 0.07, fwer


def test_tiny_field_counts_say_what_cannot_be_done():
    df = synthetic(["DMSO", "A"], 3, 10, seed=3)
    f = run(df, order=["DMSO", "A"], reference="DMSO")["levels"]["fields"]["nonparametric"]
    assert f["comparisons"][0]["smallest_p"] == pytest.approx(0.1)
    assert any("cannot give a P value below 0.1" in n for n in f["notes"])
    one = df[~((df.Condition == "A") & (df.ImageSet != "s1"))]
    res = run(one, order=["DMSO", "A"], reference="DMSO")["levels"]["fields"]["parametric"]
    assert not res["available"] and res["comparisons"] == []
    assert any("A has fewer than 2 fields" in n for n in res["notes"])


def test_no_reference_gives_the_omnibus_only():
    df = synthetic(["DMSO", "A", "B"], 3, 10, seed=4)
    res = run(df, order=["DMSO", "A", "B"], reference=None)["levels"]["cells"]["nonparametric"]
    assert res["omnibus"]["p"] is not None and res["comparisons"] == []
    assert any("No reference" in n for n in res["notes"])


@pytest.mark.parametrize("k", [3, 4])
def test_a_reference_with_too_few_fields_is_never_replaced(k):
    """Ctrl has one field: at the field level nothing is compared, whatever is left, and the
    note says why. Two conditions left must not become "C vs B"."""
    names = ["Ctrl", "B", "C", "D"][:k]
    df = synthetic(names, 3, 10, seed=8)
    df = df[~((df.Condition == "Ctrl") & (df.ImageSet != "s1"))]
    res = run(df, order=names, reference="Ctrl")
    for fam in ("nonparametric", "parametric"):
        f = res["levels"]["fields"][fam]
        assert f["comparisons"] == [], (k, fam)
        assert f["notes"][-1] == "The reference, Ctrl, has fewer than 2 fields, so nothing is compared with it at this level."
        assert f["available"] == (k > 3)  # with two conditions left there is no omnibus test to run
    assert [c["reference"] for c in res["levels"]["cells"]["nonparametric"]["comparisons"]] == ["Ctrl"] * (k - 1)


def test_two_conditions_without_a_reference_say_which_one_is_used():
    df = synthetic(["DMSO", "A"], 3, 10, seed=9)
    f = run(df, order=["DMSO", "A"], reference=None)["levels"]["cells"]["parametric"]
    assert [(c["condition"], c["reference"]) for c in f["comparisons"]] == [("A", "DMSO")]
    assert "No reference condition is chosen, so DMSO is used as the reference." in f["notes"]


@pytest.mark.parametrize("names", [["DMSO", "A"], ["DMSO", "A", "B"]])
def test_a_reference_that_is_not_a_condition_is_named_as_such(names):
    df = synthetic(names, 3, 10, seed=10)
    res = run(df, order=names, reference="DSMO")
    for level in ("cells", "fields"):
        f = res["levels"][level]["nonparametric"]
        assert f["comparisons"] == []
        assert f["notes"][-1] == "The reference, DSMO, is not one of the conditions here, so nothing is compared with it."


def test_field_means_and_holm():
    df = synthetic(["DMSO", "A", "B", "C"], 5, 8, seed=5)
    res = run(df, order=["DMSO", "A", "B", "C"], reference="DMSO", field_value="mean", adjust="holm")
    means = {c: df[df.Condition == c].groupby("ImageSet", sort=False)["X_CTCF"].mean().to_numpy() for c in ["DMSO", "A", "B", "C"]}
    want = dunn_by_hand([list(means[c]) for c in ["DMSO", "A", "B", "C"]], 0, "holm")
    got = res["levels"]["fields"]["nonparametric"]["comparisons"]
    assert [c["p_adjusted"] for c in got] == pytest.approx([p for _, p in want], rel=REL)
    assert got[0]["adjustment"] == "Holm"


def test_a_replicate_column_adds_the_replicate_level():
    df = synthetic(["DMSO", "A"], 4, 6, seed=6, replicate=True)
    res = run(df, order=["DMSO", "A"], reference="DMSO")
    assert res["has_replicates"] and "replicates" in res["levels"]
    reps = res["summary"][0]["n_replicates"]
    assert reps == 2
    meds = df[df.Condition == "A"].groupby(["Replicate", "ImageSet"])["X_CTCF"].median().groupby("Replicate").mean()
    assert close(res["summary"][1]["replicates"]["mean"], meds.mean())


def test_tables_for_csv_and_excel():
    df = synthetic(["DMSO", "A", "B"], 3, 10, seed=7)
    res = run(df, order=["DMSO", "A", "B"], reference="DMSO")
    sheets = statistics_sheets([("X_CTCF", res)])
    assert list(sheets) == [SUMMARY_SHEET, LEVEL_SHEET["cells"], LEVEL_SHEET["fields"]]
    cells = sheets[LEVEL_SHEET["cells"]]
    assert set(cells["Tests"]) == {"Rank-based", "Mean-based"}
    dunn = cells[(cells["Test"] == "Dunn's test") & (cells["Condition"] == "A")].iloc[0]
    assert close(dunn["Adjusted P"], res["levels"]["cells"]["nonparametric"]["comparisons"][0]["p_adjusted"])
    assert "pseudoreplication" in " ".join(cells["Notes"].dropna())
    csv = statistics_csv_frame([("X_CTCF", res)])
    assert csv["Table"].tolist().count(SUMMARY_SHEET) == 3 and str(csv["Cells (n)"].dtype) == "Int64"


def test_p_values_that_underflow_are_never_exported_as_zero():
    """3 conditions x 4 fields x 500 cells, means 100/200/300, SD 10: the cell-level P values
    underflow to 0 in scipy. The tables write the bound instead: numeric 1e-300 (an upper bound,
    so sorting and -log10 still work) and "< 1e-300" in the "as reported" text column."""
    r = np.random.default_rng(13)
    rows = [{"Condition": c, "ImageSet": f"s{f}", "CellID": k, "X_CTCF": r.normal(m, 10)}
            for c, m in (("A", 100), ("B", 200), ("C", 300)) for f in range(4) for k in range(500)]
    res = run(pd.DataFrame(rows), order=["A", "B", "C"], reference="A")
    assert res["levels"]["cells"]["nonparametric"]["omnibus"]["p"] == 0.0  # the engine's own number
    csv = statistics_csv_frame([("X_CTCF", res)])
    cells = csv[csv["Table"] == LEVEL_SHEET["cells"]]
    for col in ("P", "Adjusted P"):
        vals = pd.to_numeric(cells[col], errors="coerce").dropna()
        assert len(vals) and (vals > 0).all(), col
        tiny = cells[pd.to_numeric(cells[col], errors="coerce") == 1e-300]
        assert len(tiny) and (tiny[f"{col} (as reported)"] == "< 1e-300").all(), col
    kw = cells[cells["Test"] == "Kruskal-Wallis test"].iloc[0]
    assert kw["P"] == 1e-300 and kw["P (as reported)"] == "< 1e-300"
    fields = csv[(csv["Table"] == LEVEL_SHEET["fields"]) & (csv["Test"] == "Welch's t test")].iloc[0]
    assert fields["P (as reported)"] == f"{fields['P']:.4g}"
    sheets = statistics_sheets([("X_CTCF", res)])
    assert (pd.to_numeric(sheets[LEVEL_SHEET["cells"]]["P"], errors="coerce").dropna() > 0).all()


# ── The contract with the figure (frontend figure/stats-contract.json) ──


def contract_rows():
    df = synthetic(["DMSO", "FCCP", "Oligomycin", "Rotenone"], 3, 9, seed=11)
    r = np.random.default_rng(12)
    df["Red_CTCF"] = r.normal(500, 200, len(df)).round(1)
    df["Green_CTCF"] = r.normal(400, 200, len(df)).round(1)
    df.loc[[0, 7, 30], "X_CTCF"] = [0.0, -15.5, np.nan]
    df.loc[3, "Condition"] = None
    df["is_outlier_X"] = np.arange(len(df)) % 9 == 0
    two = df[df.Condition.isin(["DMSO", "FCCP"])].reset_index(drop=True)
    return {"four": df, "two": two}


CASES = [
    ("four, defaults", "four", {"measurement": {"column": "X_CTCF"}}),
    ("four, no zeros, log axis", "four", {"measurement": {"column": "X_CTCF"}, "exclude_zeros": True, "positive_only": True}),
    ("four, JC-1 ratio, Holm, field means", "four", {"measurement": {"numerator": "Red_CTCF", "denominator": "Green_CTCF"},
                                                    "adjust": "holm", "field_value": "mean"}),
    ("four, no reference", "four", {"measurement": {"column": "X_CTCF"}, "reference": None}),
    ("two groups", "two", {"measurement": {"column": "X_CTCF"}}),
]


def contract():
    from cellquant.api.schemas.quantification import StatisticsRequest
    from cellquant.api.statistics import measurement_of, statistics_for

    # The rows as the figure gets them (chart data is JSON: NaN is null), and the engine's frame
    # rebuilt from exactly those rows.
    rows = {k: [{c: (None if isinstance(x, float) and math.isnan(x) else x.item() if hasattr(x, "item") else x)
                 for c, x in rec.items()} for rec in v.to_dict(orient="records")] for k, v in contract_rows().items()}
    frames = {k: pd.DataFrame(v) for k, v in rows.items()}
    out = {"rows": rows, "cases": []}
    for name, rows, req in CASES:
        req = {"order": ["DMSO", "FCCP", "Oligomycin", "Rotenone"], "reference": "DMSO", **req}
        r = StatisticsRequest(**req)
        cells = select_cells(frames[rows], measurement_of(r.measurement), exclude_zeros=r.exclude_zeros,
                             positive_only=r.positive_only)
        out["cases"].append({"name": name, "rows": rows, "request": r.model_dump(),
                             "cells": cells[["condition", "field", "value", "row"]].values.tolist(),
                             "result": statistics_for(frames[rows], r)})
    return out


def approx_equal(a, b, path="$"):
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            approx_equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            approx_equal(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, (int, float)):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-300), path
    else:
        assert a == b, path


def test_contract_fixture_is_current():
    """The figure's vitest reads this file: the cells the figure draws must be these cells, and
    the brackets must show these P values. Regenerate with CQ_CAPTURE_STATS_CONTRACT=1."""
    got = json.loads(json.dumps(contract()))
    if os.environ.get("CQ_CAPTURE_STATS_CONTRACT"):
        CONTRACT.write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8", newline="\n")
    approx_equal(got, json.loads(CONTRACT.read_text(encoding="utf-8")))
