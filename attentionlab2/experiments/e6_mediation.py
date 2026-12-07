"""E6 – Посредничи ли гневът между текста и вниманието (само Facebook).

Извадка и дефиниции: `e08_mediation.py` на вариант 1 (пускане E6_20260915-152657).
  * публикациите във Facebook с поне 10 реакции и с непразни гневни реакции,
    реакции, валентност на текста и целева променлива;
  * X = валентност на текста (`t_valence`); M = посредникът в две форми – дял на
    гневните реакции от всички реакции и log(1 + брой гневни реакции);
  * Y в три варианта: `y_age_adjusted`; внимание без реакции (log(1 + коментари +
    споделяния), z-стойност вътре в медията); показвания (log(1 + показвания),
    z-стойност вътре в медията);
  * контроли: форматът на публикацията (фиктивни променливи) и медията; във втория
    и третия вариант – и темата (веригите от заглавия), съответно тематичната област.
    Медията, темата и областта се контролират чрез отклонения от груповите средни.
Метод: поредица от множествени регресии върху отклоненията от груповите средни:
    M ~ X + контроли             -> a
    Y ~ X + контроли             -> c  (общ ефект)
    Y ~ X + M + контроли         -> c′ (пряк ефект) и b
Косвеният ефект е a·b. Интервалът му е бутстрап по публикации, както във вариант 1
(1000 извадки, същото случайно начало) – запазен по решение на автора.
Във вариант 1: същите регресии (метод на най-малките квадрати) без таблици с
коефициенти и значимост; бутстрап интервал за a·b.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from .common import demean_two_way

TARGETS = {
    "внимание (y_age_adjusted)": "y_age_adjusted",
    "внимание без реакции": "_y_без_реакции",
    "показвания": "_y_показвания",
}
MEDIATORS = {
    "дял на гнева": "_гняв_дял",
    "брой гневни реакции (log)": "_гняв_брой",
}
MIN_REACTIONS = 10
N_BOOTSTRAP = 1000
N_BOOTSTRAP_SAMPLE = 200
MIN_ROWS = 1000
BINS = [-0.001, 0, 0.01, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0]


def z_within(values: pd.Series, groups: pd.Series) -> pd.Series:
    g = values.groupby(groups.to_numpy())
    return (values - g.transform("mean")) / g.transform("std").replace(0, np.nan)


def _solve(S: np.ndarray, target: int, predictors: list[int]) -> np.ndarray:
    """Коефициентите на регресията на колона `target` върху `predictors` от матрицата Z′WZ."""
    A = S[np.ix_(predictors, predictors)]
    return np.linalg.lstsq(A, S[predictors, target], rcond=None)[0]


def bootstrap_indirect(x, m, y, controls: np.ndarray, seed: int, n_bootstrap: int) -> np.ndarray:
    """Бутстрап разпределението на a·b – същите извадки като във вариант 1.

    Вариант 1 тегли `rng.integers(0, n, n)` за всяко повторение и оценява двете
    регресии върху изтеглените редове. Тук същите индекси се превръщат в тегла
    (колко пъти е изтеглен всеки ред), което дава същите коефициенти.
    """
    n = len(x)
    Z = np.column_stack([np.ones(n), x, m, y] + ([controls] if controls.size else []))
    k = controls.shape[1] if controls.size else 0
    ctrl = list(range(4, 4 + k))
    rng = np.random.default_rng(seed)
    out = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        S = Z.T @ (Z * w[:, None])
        a = _solve(S, 2, [0, 1] + ctrl)[1]
        b = _solve(S, 3, [0, 1, 2] + ctrl)[2]
        out[i] = a * b
    return out


def mediation(x, m, y, controls: pd.DataFrame, absorbed: int, seed: int, n_bootstrap: int) -> tuple[dict, pd.DataFrame]:
    names = list(controls.columns)
    X1 = pd.concat([pd.Series(x, name="X"), controls.reset_index(drop=True)], axis=1)
    X2 = pd.concat([pd.Series(x, name="X"), pd.Series(m, name="M"), controls.reset_index(drop=True)], axis=1)
    fa = stats.regression(X1, m, df_absorbed=absorbed)
    fc = stats.regression(X1, y, df_absorbed=absorbed)
    ff = stats.regression(X2, y, df_absorbed=absorbed)
    a, c, c_prime, b = float(fa.b[0]), float(fc.b[0]), float(ff.b[0]), float(ff.b[1])
    indirect = a * b
    boot = bootstrap_indirect(x, m, y, controls.to_numpy(float) if names else np.empty((len(x), 0)), seed, n_bootstrap)
    low, high = np.percentile(boot, [2.5, 97.5])
    est = {"a (текст → гняв)": a, "Sig. (a)": float(fa.p[0]),
           "b (гняв → внимание)": b, "Sig. (b)": float(ff.p[1]),
           "общ (c)": c, "Sig. (c)": float(fc.p[0]),
           "пряк (c′)": c_prime, "Sig. (c′)": float(ff.p[0]),
           "косвен (a·b)": indirect, "косвен, долна": float(low), "косвен, горна": float(high),
           "дял косвен": indirect / c if abs(c) >= 0.1 else np.nan,
           "потискане": bool(np.sign(indirect) != np.sign(c_prime) and abs(indirect) > 1e-9),
           "значим косвен": bool(low > 0 or high < 0),
           "R Square (Y ~ X)": fc.r2, "R Square (Y ~ X + M)": ff.r2}
    coef = pd.DataFrame([
        {"уравнение": "M ~ X", "предиктор": "X", "B": a, "Std. Error": float(fa.se[0]), "t": float(fa.t[0]), "Sig.": float(fa.p[0])},
        {"уравнение": "Y ~ X", "предиктор": "X", "B": c, "Std. Error": float(fc.se[0]), "t": float(fc.t[0]), "Sig.": float(fc.p[0])},
        {"уравнение": "Y ~ X + M", "предиктор": "X", "B": c_prime, "Std. Error": float(ff.se[0]), "t": float(ff.t[0]), "Sig.": float(ff.p[0])},
        {"уравнение": "Y ~ X + M", "предиктор": "M", "B": b, "Std. Error": float(ff.se[1]), "t": float(ff.t[1]), "Sig.": float(ff.p[1])},
    ])
    return est, coef


@register
class Mediation(Experiment):
    id = "E6"
    title = "Медиация: посредничи ли гневът между текста и вниманието"
    question = ("Минава ли връзката между валентността на текста и вниманието през гневния отклик, и остава ли това "
                "разлагане, когато се контролира темата?")
    method = ("Поредица от множествени регресии върху отклоненията от груповите средни (общ, пряк и косвен ефект); "
              "бутстрап интервал за косвения ефект, както във вариант 1")
    v1_method = "Произведение на коефициенти от OLS; бутстрап за интервала на косвения ефект"
    v1_module = "attentionlab/experiments/e08_mediation.py"

    def run(self, data, **params) -> Result:
        res = Result()
        cfg = data.cfg
        cols = ["item_id", "outlet_name", "content_format", "fb_angry", "reactions", "comments", "shares", "views",
                "t_valence", "y_age_adjusted"]
        work = data.read("frame", cols, platforms=["facebook"], sample=False)
        work["item_id"] = work["item_id"].astype(str)
        work["outlet_name"] = work["outlet_name"].astype(str)
        work = work[work["reactions"].fillna(0) >= MIN_REACTIONS]
        work = work.dropna(subset=["fb_angry", "reactions", "t_valence", "y_age_adjusted"])
        if data.sample and len(work) > data.sample:
            idx = np.random.default_rng(cfg.seed).choice(len(work), data.sample, replace=False)
            work = work.iloc[np.sort(idx)]
        work = work.reset_index(drop=True)
        if len(work) < MIN_ROWS:
            res.note(f"Само {len(work)} годни публикации; анализът не се прави.")
            return res
        n_bootstrap = N_BOOTSTRAP_SAMPLE if data.sample else N_BOOTSTRAP

        work["_гняв_дял"] = work["fb_angry"] / work["reactions"]
        work["_гняв_брой"] = np.log1p(work["fb_angry"])
        work["_y_без_реакции"] = z_within(np.log1p(work[["comments", "shares"]].fillna(0).sum(axis=1)), work["outlet_name"])
        work["_y_показвания"] = z_within(np.log1p(pd.to_numeric(work["views"], errors="coerce")), work["outlet_name"])

        dummies = pd.get_dummies(work["content_format"].astype(str), prefix="f", dtype=float)
        controls = dummies[dummies.columns[:-1]]

        # ---- тема и тематична област (готови от вариант 1) ----
        topics = data.read("topics_fb", ["item_id", "тема"], sample=False)
        topic = work["item_id"].map(pd.Series(topics["тема"].to_numpy(), index=topics["item_id"].astype(str)))
        areas = data.read("areas", ["item_id", "област"], sample=False)
        area = work["item_id"].map(pd.Series(areas["област"].to_numpy(), index=areas["item_id"].astype(str)))
        del topics, areas
        specs = [("медия", None)]
        repeated = 0
        if topic.notna().sum() >= MIN_ROWS:
            size = topic.groupby(topic).transform("size")
            repeated = int(((size > 1) & topic.notna()).sum())
            specs.append(("медия + тема", topic))
        if area.notna().sum() >= MIN_ROWS:
            specs.append(("медия + област", area))

        rows, coefs, dropped = [], [], 0
        for spec, second in specs:
            for mediator, m_col in MEDIATORS.items():
                for target, y_col in TARGETS.items():
                    if work[y_col].notna().sum() < MIN_ROWS:
                        continue
                    part = work.dropna(subset=[y_col])
                    if second is not None:
                        part = part[second.loc[part.index].notna()]
                    table = pd.concat([part["t_valence"].rename("x"), part[m_col].rename("m"), part[y_col].rename("y"),
                                       controls.loc[part.index]], axis=1).astype(float)
                    if second is None:
                        centered = table - table.groupby(part["outlet_name"].to_numpy()).transform("mean")
                        absorbed = part["outlet_name"].nunique() - 1
                    else:
                        centered, absorbed = demean_two_way(table, part["outlet_name"], second.loc[part.index])
                    ok = np.isfinite(centered.to_numpy()).all(axis=1)
                    dropped += int((~ok).sum())
                    centered = centered[ok]
                    est, coef = mediation(centered["x"].to_numpy(), centered["m"].to_numpy(), centered["y"].to_numpy(),
                                          centered[list(controls.columns)], absorbed, cfg.seed, n_bootstrap)
                    rows.append({"спецификация": spec, "посредник": mediator, "цел": target, "n": int(len(centered)), **est})
                    coef.insert(0, "цел", target)
                    coef.insert(0, "посредник", mediator)
                    coef.insert(0, "спецификация", spec)
                    coefs.append(coef)
        est = pd.DataFrame(rows)
        res.table("Разлагане на ефекта", est)
        res.table("Coefficients", pd.concat(coefs, ignore_index=True))

        shape = work.groupby(pd.cut(work["_гняв_дял"], BINS), observed=True).agg(
            публикации=("_гняв_дял", "size"), медиана_реакции=("reactions", "median"),
            медиана_показвания=("views", "median")).reset_index().rename(columns={"_гняв_дял": "дял на гнева"})
        shape["дял на гнева"] = shape["дял на гнева"].astype(str)
        res.table("Форма на връзката (защо делът подвежда)", shape)
        res.table("Описание на променливите", pd.DataFrame([
            {"роля": "X – независима", "променлива": "t_valence (валентност на текста)"},
            {"роля": "M – посредник", "променлива": "дял на гнева от всички реакции; log(1 + брой гневни реакции)"},
            {"роля": "Y – зависима", "променлива": "внимание в три варианта"},
            {"роля": "контроли", "променлива": "формат (фиктивни променливи); медия, тема или област (отклонения от груповите средни)"}]))

        def pick(spec):
            r = est[(est["спецификация"] == spec) & (est["посредник"] == "дял на гнева")
                    & (est["цел"] == "внимание (y_age_adjusted)")]
            return None if r.empty else r.iloc[0]

        for spec, suffix in (("медия", ""), ("медия + тема", " · + тема"), ("медия + област", " · + област")):
            r = pick(spec)
            if r is None:
                continue
            res.metric(f"общ ефект{suffix}", float(r["общ (c)"]))
            res.metric(f"пряк ефект{suffix}", float(r["пряк (c′)"]))
            res.metric(f"косвен ефект{suffix}", float(r["косвен (a·b)"]))
            res.metric(f"косвен ефект: долна граница{suffix}", float(r["косвен, долна"]))
            res.metric(f"косвен ефект: горна граница{suffix}", float(r["косвен, горна"]))
            res.metric(f"Sig. на общия ефект{suffix}", float(r["Sig. (c)"]))
            res.metric(f"Sig. на прекия ефект{suffix}", float(r["Sig. (c′)"]))
            if not suffix:
                res.metric("дял на косвения", float(r["дял косвен"]))
                res.metric("n", float(r["n"]))
        res.metric("n в повторена тема", float(repeated))
        res.metric("спецификации × посредници × цели", float(len(est)))
        res.metric("значими косвени ефекти", float(est["значим косвен"].sum()))
        res.metric("бутстрап извадки", float(n_bootstrap))

        res.dataset = est
        if data.sample:
            res.note(f"ПРОБА: {len(work)} публикации и {n_bootstrap} бутстрап извадки; числата не се цитират.")
        res.note("Веригата е X → M → Y: валентност на текста → гневен отклик → внимание. Точковите оценки са коефициенти "
                 "от множествени регресии върху отклоненията от груповите средни; значимостта им е с класически "
                 "стандартни грешки и степени на свобода, намалени с броя на групите. Косвеният ефект е a·b, а интервалът "
                 f"му е бутстрап по публикации ({n_bootstrap} извадки), запазен от вариант 1 по решение на автора.")
        res.note(f"Праг: най-малко {MIN_REACTIONS} реакции; при по-малко делът на гнева приема малко възможни стойности. "
                 "Твърдението важи за публикациите, които са получили отклик.")
        res.note("Делът на гнева и целевата променлива имат общ член (реакциите), затова разлагането е повторено с "
                 "внимание без реакции и с показвания, както и с броя на гневните реакции вместо дела им.")
        res.note("Темата е правдоподобен общ фактор за текста, гнева и вниманието. Затова до разлагането по медия стоят "
                 "разлагането по медия и тема и по медия и тематична област. Числата описват разлагане при допускане, "
                 "а не причинност.")
        if dropped:
            res.note(f"От регресиите са отпаднали общо {dropped} реда с липсваща стойност след центрирането.")
        return res
