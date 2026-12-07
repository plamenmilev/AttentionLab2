"""Статистическите методи на вариант 2.

Тук са само методи от списъка в т. 5 на заданието (докладът по SPSS и
дисертацията от 2012 г.): Mann-Whitney U, Wilcoxon signed ranks, t-тест,
Kruskal-Wallis, ANOVA, хи-квадрат с Cramer's V, корелация, Curve Estimation,
множествена, стъпкова и блокова регресия, линеен тренд. Единственото
изключение е корекцията на Benjamini-Hochberg (решение на автора, т. 11).

Всяка функция връща речник с таблици във вида на SPSS (Ranks, Test Statistics,
Model Summary, ANOVA, Coefficients) и със стойностите, които влизат в
метрики.csv. До всяка p-стойност има величина на ефекта.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps


# ----------------------------------------------------------------------------
# Помощни
# ----------------------------------------------------------------------------
def _clean(*arrays):
    """Премахва наблюденията с липсваща стойност в която и да е от редиците."""
    arrs = [np.asarray(a, dtype=float) for a in arrays]
    ok = np.ones(len(arrs[0]), dtype=bool)
    for a in arrs:
        ok &= np.isfinite(a)
    return [a[ok] for a in arrs]


def _tie_term(ranked_values: np.ndarray) -> float:
    """Сума (t^3 - t) по групите от равни стойности."""
    _, counts = np.unique(ranked_values, return_counts=True)
    counts = counts[counts > 1].astype(float)
    return float(np.sum(counts**3 - counts))


def benjamini_hochberg(p, alpha: float = 0.05) -> pd.DataFrame:
    """Корекция за множествени сравнения (Benjamini-Hochberg), както във вариант 1.

    Връща коригираните p-стойности (q) и кои хипотези се отхвърлят при alpha.
    Липсващите p-стойности остават извън семейството.
    """
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m:
        order = np.argsort(p[ok])
        ranked = p[ok][order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        qq = np.empty(m)
        qq[order] = np.minimum(ranked, 1.0)
        q[ok] = qq
    return pd.DataFrame({"p": p, "q (BH)": q, "значимо": q < alpha})


# ----------------------------------------------------------------------------
# Mann-Whitney U (две независими извадки)
# ----------------------------------------------------------------------------
def mann_whitney(x, y, labels=("група 1", "група 2")) -> dict:
    """Mann-Whitney U с таблиците Ranks и Test Statistics.

    Величина на ефекта: δ = 2·U₁/(n₁·n₂) − 1, където U₁ е статистиката на
    първата група. δ = P(x > y) − P(x < y); това е същото число, което във
    вариант 1 се нарича Cliff's δ. Втора величина: r = Z/√N.
    Z е с корекция за равни рангове и без корекция за непрекъснатост (както в SPSS).
    """
    (x,) = _clean(x)
    (y,) = _clean(y)
    n1, n2 = len(x), len(y)
    N = n1 + n2
    ranks = sps.rankdata(np.concatenate([x, y]))
    r1, r2 = float(ranks[:n1].sum()), float(ranks[n1:].sum())
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)
    sigma = np.sqrt(n1 * n2 / 12.0 * ((N + 1) - _tie_term(ranks) / (N * (N - 1))))
    z = (u1 - n1 * n2 / 2.0) / sigma if sigma > 0 else np.nan   # знакът следва група 1
    p = float(2 * sps.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    delta = 2.0 * u1 / (n1 * n2) - 1.0
    ranks_tbl = pd.DataFrame(
        {"Група": [labels[0], labels[1], "Total"],
         "N": [n1, n2, N],
         "Mean Rank": [r1 / n1, r2 / n2, np.nan],
         "Sum of Ranks": [r1, r2, np.nan]}
    )
    test_tbl = pd.DataFrame(
        {"Статистика": ["Mann-Whitney U", "Wilcoxon W", "Z", "Asymp. Sig. (2-tailed)",
                        "δ = 2U₁/(n₁n₂) − 1", "r = Z/√N"],
         "Стойност": [u, r1 if n1 <= n2 else r2, z, p, delta, z / np.sqrt(N)]}
    )
    return {"U": u, "U1": u1, "Z": z, "p": p, "delta": delta, "r": z / np.sqrt(N),
            "n1": n1, "n2": n2, "Ranks": ranks_tbl, "Test Statistics": test_tbl}


# ----------------------------------------------------------------------------
# Wilcoxon signed ranks (зависими извадки или една извадка срещу нула)
# ----------------------------------------------------------------------------
def wilcoxon_signed_ranks(x, y=None) -> dict:
    """Wilcoxon signed ranks за двойки (x, y) или за една редица срещу нула.

    Нулевите разлики отпадат. Z е асимптотичен, с корекция за равни рангове.
    Когато няма равни рангове и n ≤ 50, се дава и точната p-стойност.
    Величина на ефекта: r = Z/√n и ранговата бисериална корелация (T⁺ − T⁻)/(T⁺ + T⁻).
    """
    if y is None:
        (d,) = _clean(x)
    else:
        a, b = _clean(x, y)
        d = b - a                      # както в SPSS: втората минус първата
    n_all = len(d)
    ties0 = int(np.sum(d == 0))
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "Z": np.nan, "p": np.nan, "p_exact": np.nan, "r": np.nan}
    rk = sps.rankdata(np.abs(d))
    t_pos, t_neg = float(rk[d > 0].sum()), float(rk[d < 0].sum())
    mean_t = n * (n + 1) / 4.0
    var_t = n * (n + 1) * (2 * n + 1) / 24.0 - _tie_term(rk) / 48.0
    z = (t_pos - mean_t) / np.sqrt(var_t) if var_t > 0 else np.nan
    p = float(2 * sps.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    p_exact = np.nan
    if n <= 50 and _tie_term(rk) == 0:
        p_exact = float(sps.wilcoxon(d, method="exact").pvalue)
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    ranks_tbl = pd.DataFrame(
        {"": ["Negative Ranks", "Positive Ranks", "Ties", "Total"],
         "N": [n_neg, n_pos, ties0, n_all],
         "Mean Rank": [t_neg / n_neg if n_neg else np.nan, t_pos / n_pos if n_pos else np.nan, np.nan, np.nan],
         "Sum of Ranks": [t_neg, t_pos, np.nan, np.nan]}
    )
    rbc = (t_pos - t_neg) / (t_pos + t_neg)
    test_tbl = pd.DataFrame(
        {"Статистика": ["Z", "Asymp. Sig. (2-tailed)", "Exact Sig. (2-tailed)", "r = Z/√n",
                        "рангова бисериална корелация"],
         "Стойност": [z, p, p_exact, z / np.sqrt(n), rbc]}
    )
    return {"n": n, "T+": t_pos, "T-": t_neg, "Z": z, "p": p, "p_exact": p_exact,
            "r": z / np.sqrt(n), "rbc": rbc, "n_pos": n_pos, "n_neg": n_neg,
            "Ranks": ranks_tbl, "Test Statistics": test_tbl}


# ----------------------------------------------------------------------------
# t-тестове
# ----------------------------------------------------------------------------
def t_test_one_sample(x, mu: float = 0.0) -> dict:
    (x,) = _clean(x)
    n = len(x)
    mean, sd = float(np.mean(x)), float(np.std(x, ddof=1)) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    t = (mean - mu) / se if se and se > 0 else np.nan
    df = n - 1
    p = float(2 * sps.t.sf(abs(t), df)) if np.isfinite(t) else np.nan
    half = sps.t.ppf(0.975, df) * se if n > 1 else np.nan
    stats_tbl = pd.DataFrame({"N": [n], "Mean": [mean], "Std. Deviation": [sd], "Std. Error Mean": [se]})
    test_tbl = pd.DataFrame(
        {"Test Value": [mu], "t": [t], "df": [df], "Sig. (2-tailed)": [p],
         "Mean Difference": [mean - mu], "95% CI Lower": [mean - mu - half],
         "95% CI Upper": [mean - mu + half], "d на Cohen": [(mean - mu) / sd if sd else np.nan]}
    )
    return {"n": n, "mean": mean, "sd": sd, "t": t, "df": df, "p": p,
            "d": (mean - mu) / sd if sd else np.nan,
            "One-Sample Statistics": stats_tbl, "One-Sample Test": test_tbl}


def t_test_independent(x, y, labels=("група 1", "група 2")) -> dict:
    """t-тест за независими извадки с теста на Levene (двата реда на SPSS)."""
    (x,) = _clean(x)
    (y,) = _clean(y)
    n1, n2 = len(x), len(y)
    m1, m2 = x.mean(), y.mean()
    v1, v2 = x.var(ddof=1), y.var(ddof=1)
    lev = sps.levene(x, y, center="mean")       # SPSS използва отклонения от средната
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    se_eq = np.sqrt(sp2 * (1 / n1 + 1 / n2))
    t_eq, df_eq = (m1 - m2) / se_eq, n1 + n2 - 2
    se_ne = np.sqrt(v1 / n1 + v2 / n2)
    t_ne = (m1 - m2) / se_ne
    df_ne = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    grp = pd.DataFrame({"Група": list(labels), "N": [n1, n2], "Mean": [m1, m2],
                        "Std. Deviation": [np.sqrt(v1), np.sqrt(v2)],
                        "Std. Error Mean": [np.sqrt(v1 / n1), np.sqrt(v2 / n2)]})
    test = pd.DataFrame(
        {"": ["Equal variances assumed", "Equal variances not assumed"],
         "Levene F": [lev.statistic, np.nan], "Levene Sig.": [lev.pvalue, np.nan],
         "t": [t_eq, t_ne], "df": [df_eq, df_ne],
         "Sig. (2-tailed)": [2 * sps.t.sf(abs(t_eq), df_eq), 2 * sps.t.sf(abs(t_ne), df_ne)],
         "Mean Difference": [m1 - m2, m1 - m2], "Std. Error Difference": [se_eq, se_ne]}
    )
    d = (m1 - m2) / np.sqrt(sp2)
    return {"t": t_eq, "p": float(test["Sig. (2-tailed)"][0]), "t_welch": t_ne,
            "p_welch": float(test["Sig. (2-tailed)"][1]), "d": d,
            "Group Statistics": grp, "Independent Samples Test": test}


# ----------------------------------------------------------------------------
# Kruskal-Wallis и еднофакторен дисперсионен анализ
# ----------------------------------------------------------------------------
def kruskal_wallis(values, groups) -> dict:
    """Kruskal-Wallis H с величина на ефекта η²(H) = (H − k + 1)/(N − k)."""
    df_ = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": np.asarray(groups)}).dropna()
    df_["rank"] = sps.rankdata(df_["v"].to_numpy())
    N = len(df_)
    g = df_.groupby("g", sort=True)["rank"].agg(["count", "mean", "sum"])
    k = len(g)
    h = 12.0 / (N * (N + 1)) * float((g["sum"] ** 2 / g["count"]).sum()) - 3 * (N + 1)
    c = 1 - _tie_term(df_["rank"].to_numpy()) / (N**3 - N)
    h = h / c if c > 0 else np.nan
    p = float(sps.chi2.sf(h, k - 1)) if np.isfinite(h) else np.nan
    eta2 = (h - k + 1) / (N - k) if N > k else np.nan
    ranks_tbl = g.rename(columns={"count": "N", "mean": "Mean Rank", "sum": "Sum of Ranks"}).reset_index(names="Група")
    test_tbl = pd.DataFrame({"Статистика": ["Chi-Square (H)", "df", "Asymp. Sig.", "η²(H)"],
                             "Стойност": [h, k - 1, p, eta2]})
    return {"H": h, "df": k - 1, "p": p, "eta2": eta2, "N": N, "k": k,
            "Ranks": ranks_tbl, "Test Statistics": test_tbl}


def anova_oneway(values, groups) -> dict:
    """Еднофакторен дисперсионен анализ с η² = SS между / SS общо."""
    df_ = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": np.asarray(groups)}).dropna()
    N = len(df_)
    grand = df_["v"].mean()
    g = df_.groupby("g", sort=True)["v"].agg(["count", "mean", "std"])
    k = len(g)
    ssb = float((g["count"] * (g["mean"] - grand) ** 2).sum())
    sst = float(((df_["v"] - grand) ** 2).sum())
    ssw = sst - ssb
    dfb, dfw = k - 1, N - k
    f = (ssb / dfb) / (ssw / dfw) if ssw > 0 and dfb > 0 else np.nan
    p = float(sps.f.sf(f, dfb, dfw)) if np.isfinite(f) else np.nan
    tbl = pd.DataFrame(
        {"": ["Between Groups", "Within Groups", "Total"],
         "Sum of Squares": [ssb, ssw, sst], "df": [dfb, dfw, N - 1],
         "Mean Square": [ssb / dfb if dfb else np.nan, ssw / dfw if dfw else np.nan, np.nan],
         "F": [f, np.nan, np.nan], "Sig.": [p, np.nan, np.nan]}
    )
    desc = g.rename(columns={"count": "N", "mean": "Mean", "std": "Std. Deviation"}).reset_index(names="Група")
    return {"F": f, "p": p, "eta2": ssb / sst if sst > 0 else np.nan, "N": N, "k": k,
            "Descriptives": desc, "ANOVA": tbl}


# ----------------------------------------------------------------------------
# Хи-квадрат с Phi и Cramer's V
# ----------------------------------------------------------------------------
def chi_square(rows, cols) -> dict:
    ct = pd.crosstab(pd.Series(rows, name="ред"), pd.Series(cols, name="колона"))
    chi2, p, dof, _ = sps.chi2_contingency(ct.to_numpy(), correction=False)
    n = int(ct.to_numpy().sum())
    kmin = min(ct.shape) - 1
    v = np.sqrt(chi2 / (n * kmin)) if kmin > 0 else np.nan
    phi = np.sqrt(chi2 / n)
    tests = pd.DataFrame({"": ["Pearson Chi-Square", "N of Valid Cases"],
                          "Value": [chi2, n], "df": [dof, np.nan], "Asymp. Sig. (2-sided)": [p, np.nan]})
    sym = pd.DataFrame({"": ["Phi", "Cramer's V"], "Value": [phi, v], "Approx. Sig.": [p, p]})
    return {"chi2": chi2, "df": dof, "p": p, "V": v, "phi": phi, "N": n,
            "Crosstab": ct, "Chi-Square Tests": tests, "Symmetric Measures": sym}


# ----------------------------------------------------------------------------
# Корелация
# ----------------------------------------------------------------------------
def correlation(x, y, kind: str = "pearson") -> dict:
    """Корелация на Pearson или на Spearman (Pearson върху ранговете)."""
    x, y = _clean(x, y)
    n = len(x)
    if kind == "spearman":
        x, y = sps.rankdata(x), sps.rankdata(y)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"r": np.nan, "p": np.nan, "n": n}
    r = float(np.corrcoef(x, y)[0, 1])
    t = r * np.sqrt((n - 2) / max(1e-300, 1 - r * r))
    return {"r": r, "p": float(2 * sps.t.sf(abs(t), n - 2)), "n": n}


# ----------------------------------------------------------------------------
# Линейна регресия (метод на най-малките квадрати, класически стандартни грешки)
# ----------------------------------------------------------------------------
@dataclass
class Moments:
    """Достатъчните статистики за регресия: брой, средни, кръстосани произведения.

    Всички регресионни модели върху едни и същи наблюдения (множествена,
    стъпкова, блокова) се решават от тази матрица, без да се връщаме към данните.
    """
    n: int
    names: list[str]          # предикторите
    mean: np.ndarray          # средни на [X, y]
    cov: np.ndarray           # ковариационна матрица на [X, y] (делител n − 1)

    @property
    def sst(self) -> float:
        return float(self.cov[-1, -1] * (self.n - 1))


def moments(X: pd.DataFrame, y) -> Moments:
    """Достатъчни статистики; редовете с липсваща стойност отпадат (listwise)."""
    Z = np.column_stack([X.to_numpy(dtype=float), np.asarray(y, dtype=float)])
    Z = Z[np.isfinite(Z).all(axis=1)]
    n = len(Z)
    mean = Z.mean(axis=0)
    Zc = Z - mean
    cov = Zc.T @ Zc / (n - 1)
    return Moments(n=n, names=list(X.columns), mean=mean, cov=cov)


@dataclass
class Fit:
    names: list[str]
    n: int
    k: int                     # брой предиктори
    df_resid: int
    intercept: float
    b: np.ndarray
    se: np.ndarray
    se_intercept: float
    beta: np.ndarray           # стандартизирани коефициенти
    r2: float
    sse: float
    sst: float
    tolerance: np.ndarray

    @property
    def adj_r2(self) -> float:
        return 1 - (1 - self.r2) * (self.n - 1) / self.df_resid

    @property
    def see(self) -> float:    # Std. Error of the Estimate
        return float(np.sqrt(self.sse / self.df_resid))

    @property
    def t(self) -> np.ndarray:
        return self.b / self.se

    @property
    def p(self) -> np.ndarray:
        return 2 * sps.t.sf(np.abs(self.t), self.df_resid)

    @property
    def f(self) -> float:
        return ((self.sst - self.sse) / self.k) / (self.sse / self.df_resid) if self.k else np.nan

    @property
    def f_p(self) -> float:
        return float(sps.f.sf(self.f, self.k, self.df_resid)) if self.k else np.nan

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.intercept + X[self.names].to_numpy(dtype=float) @ self.b

    # --- таблици във вида на SPSS ---
    def model_summary(self) -> pd.DataFrame:
        return pd.DataFrame({"R": [np.sqrt(max(self.r2, 0.0))], "R Square": [self.r2],
                             "Adjusted R Square": [self.adj_r2],
                             "Std. Error of the Estimate": [self.see], "N": [self.n]})

    def anova(self) -> pd.DataFrame:
        ssr = self.sst - self.sse
        return pd.DataFrame(
            {"": ["Regression", "Residual", "Total"],
             "Sum of Squares": [ssr, self.sse, self.sst],
             "df": [self.k, self.df_resid, self.k + self.df_resid],
             "Mean Square": [ssr / self.k if self.k else np.nan, self.sse / self.df_resid, np.nan],
             "F": [self.f, np.nan, np.nan], "Sig.": [self.f_p, np.nan, np.nan]}
        )

    def coefficients(self, with_constant: bool = True) -> pd.DataFrame:
        rows = []
        if with_constant:
            t0 = self.intercept / self.se_intercept if self.se_intercept else np.nan
            rows.append({"": "(Constant)", "B": self.intercept, "Std. Error": self.se_intercept,
                         "Beta": np.nan, "t": t0,
                         "Sig.": 2 * sps.t.sf(abs(t0), self.df_resid) if np.isfinite(t0) else np.nan,
                         "Tolerance": np.nan})
        for i, nm in enumerate(self.names):
            rows.append({"": nm, "B": self.b[i], "Std. Error": self.se[i], "Beta": self.beta[i],
                         "t": self.t[i], "Sig.": self.p[i], "Tolerance": self.tolerance[i]})
        return pd.DataFrame(rows)


def fit_from_moments(m: Moments, names: list[str] | None = None, df_absorbed: int = 0) -> Fit:
    """Решава регресията на y върху избрани предиктори от достатъчните статистики.

    Изчислението е върху корелационната матрица (стандартизирани променливи),
    което го прави устойчиво при различни мащаби на признаците.
    df_absorbed – степени на свобода, изразходвани извън модела (например
    груповите средни, когато регресията е върху отклоненията от тях).
    """
    names = list(m.names if names is None else names)
    idx = [m.names.index(c) for c in names]
    k = len(idx)
    sd = np.sqrt(np.diag(m.cov))
    sd_y, mean_y = sd[-1], m.mean[-1]
    sst = m.sst
    df_resid = m.n - k - 1 - df_absorbed
    if k == 0:
        return Fit(names=[], n=m.n, k=0, df_resid=df_resid, intercept=mean_y, b=np.array([]),
                   se=np.array([]), se_intercept=sd_y / np.sqrt(m.n), beta=np.array([]),
                   r2=0.0, sse=sst, sst=sst, tolerance=np.array([]))
    sdx = sd[idx]
    if np.any(sdx == 0):
        const = [names[i] for i in np.where(sdx == 0)[0]]
        raise ValueError(f"Предиктор без вариация: {const}")
    R = m.cov[np.ix_(idx, idx)] / np.outer(sdx, sdx)
    ry = m.cov[idx, -1] / (sdx * sd_y)
    Rinv = np.linalg.inv(R)
    beta = Rinv @ ry
    r2 = float(ry @ beta)
    sse = sst * (1 - r2)
    mse = sse / df_resid
    b = beta * sd_y / sdx
    se = np.sqrt(mse * np.diag(Rinv) / ((m.n - 1) * sdx**2))
    mx = m.mean[idx]
    cxx_inv = Rinv / np.outer(sdx, sdx) / (m.n - 1)
    intercept = mean_y - float(mx @ b)
    se0 = float(np.sqrt(mse * (1.0 / m.n + mx @ cxx_inv @ mx)))
    return Fit(names=names, n=m.n, k=k, df_resid=df_resid, intercept=intercept, b=b, se=se,
               se_intercept=se0, beta=beta, r2=r2, sse=sse, sst=sst, tolerance=1.0 / np.diag(Rinv))


def regression(X: pd.DataFrame, y, df_absorbed: int = 0) -> Fit:
    """Множествена линейна регресия (метод Enter)."""
    return fit_from_moments(moments(X, y), df_absorbed=df_absorbed)


def r2_out_of_sample(fit: Fit, X: pd.DataFrame, y) -> float:
    """R² върху нови данни: 1 − Σ(y − ŷ)² / Σ(y − ȳ)², ȳ е средната на новите данни."""
    y = np.asarray(y, dtype=float)
    pred = fit.predict(X)
    ok = np.isfinite(pred) & np.isfinite(y)
    y, pred = y[ok], pred[ok]
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


# ----------------------------------------------------------------------------
# Curve Estimation: линеен срещу квадратичен модел
# ----------------------------------------------------------------------------
def curve_estimation(x, y, models=("linear", "quadratic")) -> dict:
    """Curve Estimation с линеен и квадратичен модел (една независима променлива).

    Връща обобщаваща таблица (както Model Summary and Parameter Estimates в SPSS)
    и теста за прираста на R² от квадратичния член (F change).
    """
    x, y = _clean(x, y)
    X = pd.DataFrame({"x": x, "x²": x * x})
    m = moments(X, y)
    fits = {}
    if "linear" in models:
        fits["Linear"] = fit_from_moments(m, ["x"])
    if "quadratic" in models:
        fits["Quadratic"] = fit_from_moments(m, ["x", "x²"])
    rows = []
    for nm, f in fits.items():
        rows.append({"Equation": nm, "R Square": f.r2, "F": f.f, "df1": f.k, "df2": f.df_resid,
                     "Sig.": f.f_p, "Constant": f.intercept, "b1": f.b[0],
                     "b2": f.b[1] if f.k > 1 else np.nan})
    out = {"n": m.n, "fits": fits, "Model Summary and Parameter Estimates": pd.DataFrame(rows)}
    if len(fits) == 2:
        lin, quad = fits["Linear"], fits["Quadratic"]
        f_change = (lin.sse - quad.sse) / (quad.sse / quad.df_resid)
        out["F change"] = float(f_change)
        out["Sig. F change"] = float(sps.f.sf(f_change, 1, quad.df_resid))
        b1, b2 = quad.b
        out["връх (x*)"] = float(-b1 / (2 * b2)) if b2 != 0 else np.nan
        out["x min"], out["x max"] = float(x.min()), float(x.max())
    return out


# ----------------------------------------------------------------------------
# Блокова (йерархична) регресия: прираст на R² при добавяне на блок
# ----------------------------------------------------------------------------
def block_regression(m: Moments, blocks: dict[str, list[str]]) -> pd.DataFrame:
    """Въвежда блоковете от предиктори един след друг (в дадения ред).

    Таблицата е Model Summary с Change Statistics: R Square Change, F Change,
    df1, df2, Sig. F Change.
    """
    rows, used, prev = [], [], fit_from_moments(m, [])
    for name, cols in blocks.items():
        used = used + [c for c in cols if c not in used]
        f = fit_from_moments(m, used)
        df1 = f.k - prev.k
        f_change = ((prev.sse - f.sse) / df1) / (f.sse / f.df_resid) if df1 > 0 else np.nan
        rows.append({"Model": f"+ {name}", "Предиктори": f.k, "R": np.sqrt(max(f.r2, 0)),
                     "R Square": f.r2, "Adjusted R Square": f.adj_r2,
                     "Std. Error of the Estimate": f.see, "R Square Change": f.r2 - prev.r2,
                     "F Change": f_change, "df1": df1, "df2": f.df_resid,
                     "Sig. F Change": sps.f.sf(f_change, df1, f.df_resid) if df1 > 0 else np.nan})
        prev = f
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Стъпкова регресия (метод Stepwise на SPSS)
# ----------------------------------------------------------------------------
def stepwise_regression(m: Moments, p_enter: float = 0.05, p_remove: float = 0.10,
                        tolerance: float = 1e-4, max_steps: int | None = None) -> dict:
    """Стъпкова регресия с критериите на SPSS по подразбиране.

    На всяка стъпка влиза предикторът с най-малка p-стойност на F за включване
    (ако е под p_enter); след това се проверява дали някой от включените не
    трябва да отпадне (p над p_remove). Списъкът на избраните предиктори НЕ е
    класация по важност: между силно корелирани признаци изборът е произволен.
    """
    selected: list[str] = []
    history = []
    sd = np.sqrt(np.diag(m.cov))
    current = fit_from_moments(m, [])
    max_steps = max_steps or 4 * len(m.names)
    for step in range(1, max_steps + 1):
        best, best_p, best_fit = None, 1.0, None
        best_f = -np.inf
        for c in m.names:
            if c in selected:
                continue
            # кандидат, който е (почти) линейна комбинация на избраните, не се оценява:
            # матрицата би била особена (напр. t_valence = t_positive − t_negative)
            if sd[m.names.index(c)] > 0 and _tolerance_against(m, selected, c, sd) < tolerance:
                continue
            try:
                f = fit_from_moments(m, selected + [c])
            except (np.linalg.LinAlgError, ValueError):
                continue
            if not np.isfinite(f.tolerance).all() or f.tolerance.min() < tolerance:
                continue
            f_enter = (current.sse - f.sse) / (f.sse / f.df_resid)
            p_c = float(sps.f.sf(f_enter, 1, f.df_resid))
            # при неразличими p-стойности (нула при голям обем) решава по-голямото F
            if (p_c < best_p) or (p_c == best_p and f_enter > best_f):
                best, best_p, best_fit, best_f = c, p_c, f, f_enter
        if best is None or best_p >= p_enter:
            break
        selected.append(best)
        history.append({"Step": len(history) + 1, "Entered": best, "Removed": "",
                        "R Square": best_fit.r2, "Adjusted R Square": best_fit.adj_r2,
                        "R Square Change": best_fit.r2 - current.r2, "F to enter/remove": best_f,
                        "Sig.": best_p, "Предиктори": len(selected)})
        current = best_fit
        # проверка за отпадане
        while len(selected) > 1:
            pv = current.p
            worst = int(np.argmax(pv))
            if pv[worst] <= p_remove or current.names[worst] == best:
                break
            removed = current.names[worst]
            selected.remove(removed)
            new = fit_from_moments(m, selected)
            history.append({"Step": len(history) + 1, "Entered": "", "Removed": removed,
                            "R Square": new.r2, "Adjusted R Square": new.adj_r2,
                            "R Square Change": new.r2 - current.r2,
                            "F to enter/remove": float(current.t[worst] ** 2),
                            "Sig.": float(pv[worst]), "Предиктори": len(selected)})
            current = new
    return {"fit": current, "selected": selected,
            "Variables Entered/Removed": pd.DataFrame(history)}


# ----------------------------------------------------------------------------
# Линеен тренд на динамичен ред
# ----------------------------------------------------------------------------
def linear_trend(y, t=None) -> dict:
    """Линеен тренд y = a + b·t (t = 1, 2, …, ако не е даден)."""
    y = np.asarray(y, dtype=float)
    t = np.arange(1, len(y) + 1, dtype=float) if t is None else np.asarray(t, dtype=float)
    t, y = _clean(t, y)
    if len(y) < 3 or np.std(y) == 0:
        return {"n": len(y), "slope": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "r2": np.nan,
                "intercept": np.nan}
    f = regression(pd.DataFrame({"t": t}), y)
    return {"n": f.n, "slope": float(f.b[0]), "se": float(f.se[0]), "t": float(f.t[0]),
            "p": float(f.p[0]), "r2": f.r2, "intercept": f.intercept, "fit": f}


# ----------------------------------------------------------------------------
# Отклонения от груповите средни (за регресия „вътре в групата“)
# ----------------------------------------------------------------------------
def demean(df: pd.DataFrame, cols: list[str], by: list[str] | str) -> tuple[pd.DataFrame, int]:
    """Изважда груповата средна от всяка колона.

    Връща отклоненията и броя на групите. При регресия върху отклоненията
    степените на свобода се намаляват с (брой групи − 1): df_absorbed = G − 1.
    """
    g = df.groupby(by, sort=False, observed=True)
    out = df[cols] - g[cols].transform("mean")
    return out, g.ngroups


# ----------------------------------------------------------------------------
# Динамични редове: Durbin-Watson и сезонна декомпозиция
# ----------------------------------------------------------------------------
def durbin_watson(residuals) -> float:
    """Статистика на Durbin-Watson за автокорелация на остатъците (около 2 = няма)."""
    e = np.asarray(residuals, dtype=float)
    return float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2)) if e.size > 1 and np.sum(e ** 2) > 0 else np.nan


def trend_with_diagnostics(y, t=None) -> dict:
    """Линеен тренд плюс Durbin-Watson на остатъците."""
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y), dtype=float) if t is None else np.asarray(t, dtype=float)
    t, y = _clean(t, y)
    out = linear_trend(y, t)
    if np.isfinite(out["slope"]):
        out["dw"] = durbin_watson(y - (out["intercept"] + out["slope"] * t))
    else:
        out["dw"] = np.nan
    return out






def seasonal_decomposition(y, period: int = 12) -> dict:
    """Адитивна сезонна декомпозиция с центрирана пълзяща средна (както Seasonal Decomposition в SPSS).

    Връща сезонните компоненти и сезонно изчистения ред (наблюдавано − сезонност).
    Нужни са поне два пълни периода.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 2 * period or not np.isfinite(y).all():
        return {"ok": False}
    # центрирана пълзяща средна 2×period
    w = np.r_[0.5, np.ones(period - 1), 0.5] / period
    trend = np.full(n, np.nan)
    half = period // 2
    trend[half:n - half] = np.convolve(y, w, mode="valid")
    detr = y - trend
    seasonal = np.array([np.nanmean(detr[i::period]) for i in range(period)])
    seasonal = seasonal - seasonal.mean()
    seas_full = np.resize(seasonal, n)
    return {"ok": True, "seasonal": seasonal, "adjusted": y - seas_full, "trend_cycle": trend}




# ----------------------------------------------------------------------------
# Метод Enter с проверка на толеранса (както в SPSS)
# ----------------------------------------------------------------------------
def enter_with_tolerance(m: Moments, names: list[str] | None = None, tolerance: float = 1e-4):
    """Кои предиктори влизат в модела при метод Enter.

    Предикторите се въвеждат в дадения ред; предиктор, чийто толеранс спрямо вече
    въведените е под прага (по подразбиране 0,0001, както в SPSS) или който няма
    вариация, не влиза. Връща (въведени, изключени).
    """
    names = list(m.names if names is None else names)
    sd = np.sqrt(np.diag(m.cov))
    entered, excluded = [], []
    for c in names:
        j = m.names.index(c)
        if not np.isfinite(sd[j]) or sd[j] <= 1e-9 * np.nanmax(sd[:-1]):
            excluded.append(c)
            continue
        tol = _tolerance_against(m, entered, c, sd)
        (entered if tol >= tolerance else excluded).append(c)
    return entered, excluded


def _tolerance_against(m: Moments, others: list[str], c: str, sd: np.ndarray | None = None) -> float:
    """Толеранс на предиктора c спрямо предикторите others: 1 − R² на c върху тях."""
    if not others:
        return 1.0
    sd = np.sqrt(np.diag(m.cov)) if sd is None else sd
    idx = [m.names.index(e) for e in others]
    j = m.names.index(c)
    R = m.cov[np.ix_(idx, idx)] / np.outer(sd[idx], sd[idx])
    r = m.cov[idx, j] / (sd[idx] * sd[j])
    try:
        return 1.0 - float(r @ np.linalg.solve(R, r))
    except np.linalg.LinAlgError:
        return 0.0


def regression_enter(X: pd.DataFrame, y, tolerance: float = 1e-4, df_absorbed: int = 0):
    """Множествена регресия (Enter) с изключване на предикторите под прага на толеранса."""
    m = moments(X, y)
    entered, excluded = enter_with_tolerance(m, tolerance=tolerance)
    return fit_from_moments(m, entered, df_absorbed=df_absorbed), excluded
