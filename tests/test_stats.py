"""Проверка на методите срещу scipy и statsmodels върху изкуствени данни.

    python -m pytest tests -q      (или: python tests/test_stats.py)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from attentionlab2 import stats as S
from attentionlab2 import checks_stats as C

rng = np.random.default_rng(42)


def test_mann_whitney():
    x = rng.normal(0, 1, 4000).round(1)          # с равни стойности
    y = rng.normal(0.1, 1.2, 6000).round(1)
    r = S.mann_whitney(x, y)
    ref = sps.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic", use_continuity=False)
    assert np.isclose(r["U1"], ref.statistic)
    assert np.isclose(r["p"], ref.pvalue, rtol=1e-9)
    # δ = P(x>y) − P(x<y), пресметнато по двойки
    brute = (np.sign(x[:, None] - y[None, :])).mean()
    assert np.isclose(r["delta"], brute, atol=1e-12)


def test_wilcoxon():
    d = rng.normal(0.3, 1, 14)
    r = S.wilcoxon_signed_ranks(d)
    ref = sps.wilcoxon(d, method="exact")
    assert np.isclose(r["p_exact"], ref.pvalue)
    assert np.isclose(min(r["T+"], r["T-"]), ref.statistic)
    a, b = rng.normal(0, 1, 300).round(1), rng.normal(0.1, 1, 300).round(1)
    r2 = S.wilcoxon_signed_ranks(a, b)
    ref2 = sps.wilcoxon(b, a, method="asymptotic", correction=False)
    assert np.isclose(r2["p"], ref2.pvalue, rtol=1e-9)


def test_t_tests():
    x = rng.normal(0.2, 1, 14)
    r = S.t_test_one_sample(x)
    ref = sps.ttest_1samp(x, 0)
    assert np.isclose(r["t"], ref.statistic) and np.isclose(r["p"], ref.pvalue)
    a, b = rng.normal(0, 1, 200), rng.normal(0.3, 2, 150)
    r = S.t_test_independent(a, b)
    assert np.isclose(r["p"], sps.ttest_ind(a, b).pvalue)
    assert np.isclose(r["p_welch"], sps.ttest_ind(a, b, equal_var=False).pvalue)


def test_kruskal_anova_chi2():
    v = rng.gamma(2, 1, 3000).round(1)
    g = rng.integers(0, 14, 3000)
    v = v + g * 0.02
    r = S.kruskal_wallis(v, g)
    ref = sps.kruskal(*[v[g == k] for k in range(14)])
    assert np.isclose(r["H"], ref.statistic) and np.isclose(r["p"], ref.pvalue)
    r = S.anova_oneway(v, g)
    ref = sps.f_oneway(*[v[g == k] for k in range(14)])
    assert np.isclose(r["F"], ref.statistic) and np.isclose(r["p"], ref.pvalue)
    a, b = rng.integers(0, 3, 2000), rng.integers(0, 4, 2000)
    r = S.chi_square(a, b)
    ref = sps.chi2_contingency(pd.crosstab(a, b).to_numpy(), correction=False)
    assert np.isclose(r["chi2"], ref[0]) and np.isclose(r["p"], ref[1])
    assert np.isclose(r["V"], sps.contingency.association(pd.crosstab(a, b).to_numpy(), method="cramer"))


def test_regression_and_curve():
    n = 20000
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    X["f"] = X["a"] * 0.9 + X["f"] * 0.3          # корелирани предиктори
    X["g"] = rng.integers(0, 2, n) * 1000.0        # друг мащаб
    y = 0.5 * X["a"] - 0.2 * X["c"] + 0.0003 * X["g"] + rng.normal(size=n)
    f = S.regression(X, y)
    ref = sm.OLS(y, sm.add_constant(X)).fit()
    assert np.allclose(f.b, ref.params[1:], rtol=1e-8)
    assert np.allclose(f.se, ref.bse[1:], rtol=1e-8)
    assert np.isclose(f.intercept, ref.params.iloc[0]) and np.isclose(f.se_intercept, ref.bse.iloc[0])
    assert np.isclose(f.r2, ref.rsquared) and np.isclose(f.adj_r2, ref.rsquared_adj)
    assert np.isclose(f.f, ref.fvalue) and np.allclose(f.p, ref.pvalues[1:], rtol=1e-6, atol=1e-300)
    # квадратичен модел с много слаб ефект (както в E3)
    x = rng.normal(0, 12, 600000)
    yy = 0.0003 * x - 5e-6 * x * x + rng.normal(size=x.size)
    ce = S.curve_estimation(x, yy)
    ref = sm.OLS(yy, sm.add_constant(np.column_stack([x, x * x]))).fit()
    q = ce["fits"]["Quadratic"]
    assert np.allclose(q.b, ref.params[1:], rtol=1e-7)
    assert np.isclose(q.r2, ref.rsquared, rtol=1e-7)
    assert np.isclose(q.p[1], ref.pvalues[2], rtol=1e-6)
    lin = sm.OLS(yy, sm.add_constant(x)).fit()
    assert np.isclose(ce["fits"]["Linear"].r2, lin.rsquared, rtol=1e-7)


def test_blocks_stepwise_bh():
    n = 5000
    X = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"x{i}" for i in range(8)])
    y = 0.4 * X["x0"] + 0.2 * X["x3"] - 0.1 * X["x5"] + rng.normal(size=n)
    m = S.moments(X, y)
    tb = S.block_regression(m, {"A": ["x0", "x1"], "B": ["x2", "x3"], "C": ["x4", "x5", "x6", "x7"]})
    full = sm.OLS(y, sm.add_constant(X)).fit()
    assert np.isclose(tb["R Square"].iloc[-1], full.rsquared)
    r_a = sm.OLS(y, sm.add_constant(X[["x0", "x1"]])).fit().rsquared
    assert np.isclose(tb["R Square"].iloc[0], r_a)
    sw = S.stepwise_regression(m)
    assert set(["x0", "x3", "x5"]) <= set(sw["selected"]) and len(sw["selected"]) <= 5
    # точна линейна комбинация (като t_valence = t_positive − t_negative): не влиза и не дава предупреждение
    import warnings
    Xc = X.assign(comb=X["x0"] - X["x3"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        swc = S.stepwise_regression(S.moments(Xc, y))
    assert "comb" not in swc["selected"] or not {"x0", "x3"} <= set(swc["selected"])
    assert np.isfinite(swc["fit"].se).all()
    p = rng.uniform(size=40) ** 3
    bh = S.benjamini_hochberg(p)
    assert np.allclose(bh["q (BH)"], multipletests(p, method="fdr_bh")[1])


def test_demean_equals_dummies():
    n = 3000
    g = rng.integers(0, 12, n)
    df = pd.DataFrame({"x1": rng.normal(size=n) + g * 0.1, "x2": rng.normal(size=n), "g": g})
    df["y"] = 0.3 * df["x1"] - 0.2 * df["x2"] + g * 0.5 + rng.normal(size=n)
    dm, G = S.demean(df, ["x1", "x2", "y"], "g")
    f = S.regression(dm[["x1", "x2"]], dm["y"], df_absorbed=G - 1)
    D = pd.get_dummies(df["g"], drop_first=True, dtype=float)
    ref = sm.OLS(df["y"], sm.add_constant(pd.concat([df[["x1", "x2"]], D], axis=1))).fit()
    assert np.allclose(f.b, ref.params[1:3], rtol=1e-8)
    assert np.allclose(f.se, ref.bse[1:3], rtol=1e-8)


def test_prais_winsten():
    n, rho_true = 60, 0.6
    u = rng.normal(0, 0.01, n)
    e = np.zeros(n)
    e[0] = u[0] / np.sqrt(1 - rho_true ** 2)
    for i in range(1, n):
        e[i] = rho_true * e[i - 1] + u[i]
    t = np.arange(n, dtype=float)
    y = 0.1 + 0.002 * t + e
    r = C.prais_winsten(y)
    assert r["converged"]
    # неподвижна точка: ρ е автокорелацията на остатъците от крайния тренд
    res = y - (r["intercept"] + r["slope"] * t)
    assert np.isclose(r["rho"], np.dot(res[1:], res[:-1]) / np.dot(res[:-1], res[:-1]), atol=1e-6)
    # при същото ρ Prais-Winsten е точно GLS с AR(1) ковариация
    V = r["rho"] ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    ref = sm.GLS(y, sm.add_constant(t), sigma=V).fit()
    assert np.isclose(r["slope"], ref.params[1], rtol=1e-8)
    assert np.isclose(r["se"], ref.bse[1] * np.sqrt((n - 2) / (n - 3)), rtol=1e-8)   # df n − 3 срещу n − 2
    # без автокорелация е почти обикновеният тренд
    y0 = 0.1 + 0.002 * t + rng.normal(0, 0.01, n)
    assert abs(C.prais_winsten(y0)["slope"] - S.linear_trend(y0, t)["slope"]) < 2e-4


def test_wild_cluster_bootstrap():
    """Векторизираният WCR (E5) дава същото като повторна оценка на модела при всяко повторение."""
    from attentionlab2.experiments.e5_coefficients import wild_cluster_p, WEBB
    n, k, G = 400, 4, 9
    gid = rng.integers(0, G, n)
    X = rng.normal(size=(n, k)) + rng.normal(size=(G, k))[gid]
    y = 0.15 * X[:, 1] + rng.normal(size=n) + rng.normal(size=G)[gid]
    W = WEBB[rng.integers(0, 6, size=(199, G))]

    def crve_t(yv, j):
        A = sm.add_constant(X)
        b = np.linalg.lstsq(A, yv, rcond=None)[0]
        u = yv - A @ b
        inv = np.linalg.inv(A.T @ A)
        meat = sum(np.outer(s, s) for s in (A[gid == g].T @ u[gid == g] for g in range(G)))
        return b[j + 1] / np.sqrt((inv @ meat @ inv)[j + 1, j + 1] * G / (G - 1))
    for j in range(k):
        A0 = sm.add_constant(np.delete(X, j, axis=1))
        f0 = A0 @ np.linalg.lstsq(A0, y, rcond=None)[0]
        t0 = crve_t(y, j)
        ts = np.array([crve_t(f0 + (y - f0) * w[gid], j) for w in W])
        assert np.isclose(wild_cluster_p(X, y, gid, j, W), (np.abs(ts) >= abs(t0)).mean())


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
