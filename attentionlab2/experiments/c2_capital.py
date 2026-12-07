"""C2 – Функция на когнитивния капитал: множествена регресия с квадрати и взаимодействие.

Извадка и дефиниции: `c2_capital.py` на вариант 1.
  * двойките уеб заглавие ↔ видео с измерени гледания и дисонанс (dissonance_pairs);
  * E – емоционален интензитет на уеб заглавието: средна на шест стандартизирани
    афективни признака; Δ – стандартизираният дисонанс текст–образ (мярката е от вариант 1);
  * A – логаритъм на гледанията, изчистен от възрастта на видеото вътре в медията и стандартизиран;
  * D(E, Δ) = λ_E·E² + λ_Δ·Δ² се задава (λ_E = 0,15; λ_Δ = 0,30), не се оценява;
  * оптимумът на N = A − D се търси върху мрежа 120 × 120 между 2-ия и 98-ия персентил.
Метод: множествена линейна регресия на A върху E, Δ, E², Δ² и E×Δ (класически
стандартни грешки; във вариант 1 – робастни HC3). Коефициентите и оптимумът са същите величини.

Проверка, добавена след пилота (22.11.2026; не е избрана предварително):
(а) коефициентите с робастни грешки HC3, както във вариант 1; (б) таблицата на
вариант 1 за чувствителността на оптимума към λ (λ_E ∈ {0; 0,05; 0,15; 0,30; 0,50},
λ_Δ ∈ {0; 0,15; 0,30; 0,60}) и делът на зададената кривина в общата; (в) бутстрап
на оптимума при λ от метода – по двойки и по медии (1000 повторения, начално число
от конфигурацията), защото двойките от една медия не са независими; (г) моделът
без съмнителните двойки уеб ↔ YouTube по критериите от проверката на A2 (толкова
общи думи, колкото случайни двойки; различни дати в двете заглавия), с E, Δ и A
от целия модел, за да е оптимумът в същите единици; (д) повърхността поотделно по
четвъртини от периода (по дата на видеото) и по медии с поне 500 двойки, със
същите E, Δ и A. Основните таблици и метрики не са променени.

Признаците на уеб заглавията се вземат готови от основната таблица (ред на уеб
публикацията със същия идентификатор), вместо да се извличат наново от текста.

Добавка от 24.11.2026 (раздел 16 на „методи и решения“) – три таблици на вариант 1,
на които стъпва Глава Пета и които дотук липсваха в основните изходи. И трите следват
от същата регресия и от зададените λ; нов метод няма:
  * зоната около оптимума – точките от мрежата с нетна стойност в рамките на 5 % от
    максималната, площта ѝ и делът на действителните публикации в нея;
  * чувствителността на оптимума към λ (мрежата на вариант 1: 5 × 4 комбинации), със
    стационарната точка от първите производни и с дела на зададената кривина;
  * трите скали на интензитета на вариант 1 (4 маркера; 6 афективни – избраната;
    6 афективни + типографски): под на скалата, дял с поне два маркера, корелация с
    избраната скала и същата регресия и оптимум при всяка.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .. import stats
from ..base import Experiment, Result, register

INTENSITY = ["t_arousal", "t_abs_valence", "t_intensifier", "t_exclamations", "t_superlative", "t_imperative"]
LAMBDA_E, LAMBDA_D = 0.15, 0.30
SENS_E, SENS_D = (0.0, 0.05, 0.15, 0.30, 0.50), (0.0, 0.15, 0.30, 0.60)   # мрежата на вариант 1
BOOT_REPS = 1000
TERMS = ["(Constant)", "E", "Δ", "E²", "Δ²", "E×Δ"]
ZONE_SHARE = 0.05      # зоната: нетна стойност в рамките на 5 % от максималната (както във вариант 1)
CHOSEN_SCALE = "6 афективни"
SCALES = {             # скалите на интензитета във вариант 1 (INTENSITY_SCALES)
    "4 маркера": ["t_arousal", "t_abs_valence", "t_intensifier", "t_exclamations"],
    CHOSEN_SCALE: INTENSITY,
    "6 афективни + типографски": INTENSITY + ["t_all_caps_words", "t_upper_share"],
}


def scale_score(raw: pd.DataFrame) -> pd.Series:
    """Интензитет по дадена скала: средна на стандартизираните съставки (както E в модела)."""
    return ((raw - raw.mean()) / raw.std().replace(0, np.nan)).mean(axis=1)


def fit_surface(e, d, a) -> tuple[dict, object]:
    """Регресията A ~ E, Δ, E², Δ², E×Δ; връща коефициентите по име и самата оценка."""
    e, d = np.asarray(e, float), np.asarray(d, float)
    X = pd.DataFrame({"E": e, "Δ": d, "E²": e ** 2, "Δ²": d ** 2, "E×Δ": e * d})
    f = stats.regression(X, np.asarray(a, float))
    return {"(Constant)": f.intercept, **dict(zip(f.names, f.b))}, f


def stationary(c: dict, le: float, ld: float) -> tuple[float, float]:
    """Стационарната точка на N = A − D от първите производни (линейна система 2 × 2)."""
    a = np.array([[2 * (c["E²"] - le), c["E×Δ"]], [c["E×Δ"], 2 * (c["Δ²"] - ld)]])
    if abs(np.linalg.det(a)) < 1e-12:
        return np.nan, np.nan
    st = np.linalg.solve(a, -np.array([c["E"], c["Δ"]]))
    return float(st[0]), float(st[1])


def residualize(frame: pd.DataFrame) -> pd.Series:
    """Гледания, изчистени от възрастта и от медията, стандартизирани (проста регресия вътре в медията)."""
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, g in frame.groupby("медия"):
        sub = g[g["log_гледания"].notna() & g["age_days"].notna()]
        if len(sub) < 20:
            continue
        y = sub["log_гледания"].to_numpy(float)
        x = np.log1p(sub["age_days"].to_numpy(float))
        if np.std(x) > 1e-9:
            f = stats.regression(pd.DataFrame({"x": x}), y)
            y = y - (f.intercept + f.b[0] * x)
        sd = y.std()
        result.loc[sub.index] = (y - y.mean()) / sd if sd > 0 else 0.0
    return result


def surface(c: dict, e, d):
    return c["(Constant)"] + c["E"] * e + c["Δ"] * d + c["E²"] * e**2 + c["Δ²"] * d**2 + c["E×Δ"] * e * d


def grid_optimum(c: dict, e: np.ndarray, d: np.ndarray, le: float, ld: float) -> dict:
    """Максимумът на N = A − D върху мрежата 120 × 120 между 2-ия и 98-ия персентил (както в метода)."""
    ge = np.linspace(np.quantile(e, 0.02), np.quantile(e, 0.98), 120)
    gd = np.linspace(np.quantile(d, 0.02), np.quantile(d, 0.98), 120)
    me, md = np.meshgrid(ge, gd)
    net = surface(c, me, md) - (le * me**2 + ld * md**2)
    b = np.unravel_index(np.argmax(net), net.shape)
    a = np.array([[2 * (c["E²"] - le), c["E×Δ"]], [c["E×Δ"], 2 * (c["Δ²"] - ld)]])
    st = np.linalg.solve(a, -np.array([c["E"], c["Δ"]])) if abs(np.linalg.det(a)) > 1e-12 else (np.nan, np.nan)
    return {"E": float(me[b]), "Δ": float(md[b]), "N": float(net[b]), "E на ръба": bool(b[1] in (0, len(ge) - 1)),
            "Δ на ръба": bool(b[0] in (0, len(gd) - 1)), "стационарна E": float(st[0]), "стационарна Δ": float(st[1])}


def hc3_table(X: pd.DataFrame, y: pd.Series, alpha: float) -> pd.DataFrame:
    """Коефициентите с класически и с робастни грешки HC3 (грешките на вариант 1)."""
    import statsmodels.api as sm
    A = sm.add_constant(X, has_constant="add")
    ols = sm.OLS(y.to_numpy(float), A.to_numpy(float)).fit()
    hc3 = sm.OLS(y.to_numpy(float), A.to_numpy(float)).fit(cov_type="HC3")
    out = pd.DataFrame({"член": TERMS, "B": ols.params, "Std. Error (класически)": ols.bse, "Sig. (класически)": ols.pvalues,
                        "Std. Error (HC3)": hc3.bse, "t (HC3)": hc3.tvalues, "Sig. (HC3)": hc3.pvalues})
    out["значимостта се сменя"] = (out["Sig. (класически)"] < alpha) != (out["Sig. (HC3)"] < alpha)
    return out


def bootstrap_optimum(model: pd.DataFrame, seed: int, reps: int = BOOT_REPS) -> pd.DataFrame:
    """Бутстрап на оптимума при λ от метода: по двойки и по медии (цели медии с връщане)."""
    e, d, y = (model[c].to_numpy(float) for c in ("E", "Δ", "A"))
    A = np.column_stack([np.ones(len(e)), e, d, e**2, d**2, e * d])
    med = pd.factorize(model["медия"])[0]
    G = int(med.max()) + 1
    by = [np.flatnonzero(med == g) for g in range(G)]
    rng = np.random.default_rng(seed)
    rows = []
    for kind in ("по двойки", "по медии"):
        draws = []
        for _ in range(reps):
            ix = rng.integers(0, len(y), len(y)) if kind == "по двойки" else np.concatenate([by[g] for g in rng.integers(0, G, G)])
            c = dict(zip(TERMS, np.linalg.lstsq(A[ix], y[ix], rcond=None)[0]))
            o = grid_optimum(c, e[ix], d[ix], LAMBDA_E, LAMBDA_D)
            draws.append((o["E"], o["Δ"], o["E на ръба"], c["E"] > 0, c["E²"] < 0, o["E"] <= e[ix].min() + 1e-9))
        x = np.array(draws, dtype=float)
        rows.append({"бутстрап": kind, "повторения": reps, "единици": len(y) if kind == "по двойки" else G,
                     "E* 2,5 %": np.quantile(x[:, 0], 0.025), "E* 97,5 %": np.quantile(x[:, 0], 0.975),
                     "Δ* 2,5 %": np.quantile(x[:, 1], 0.025), "Δ* 97,5 %": np.quantile(x[:, 1], 0.975),
                     "дял с E* на ръба на мрежата": x[:, 2].mean(), "дял с E* на пода на скалата": x[:, 5].mean(),
                     "дял с β(E) > 0": x[:, 3].mean(), "дял с β(E²) < 0": x[:, 4].mean()})
    return pd.DataFrame(rows)


def _fit_subset(sub: pd.DataFrame, name: str) -> dict:
    """Повърхността и оптимумът върху подизвадка; E, Δ и A са от целия модел (същите единици)."""
    import statsmodels.api as sm
    e, d = sub["E"].to_numpy(float), sub["Δ"].to_numpy(float)
    A = np.column_stack([np.ones(len(e)), e, d, e**2, d**2, e * d])
    r = sm.OLS(sub["A"].to_numpy(float), A).fit(cov_type="HC3")
    c = dict(zip(TERMS, r.params))
    opt, lam0 = grid_optimum(c, e, d, LAMBDA_E, LAMBDA_D), grid_optimum(c, e, d, 0.0, LAMBDA_D)
    row = {"извадка": name, "двойки": len(sub), "R Square": r.rsquared}
    for t, b, p in zip(TERMS[1:], r.params[1:], r.pvalues[1:]):
        row[f"B {t}"], row[f"Sig. (HC3) {t}"] = b, p
    row.update({"оптимален E": opt["E"], "оптимален Δ": opt["Δ"], "персентил на E*": float((e <= opt["E"]).mean()),
                "E* при λ_E = 0 на ръба на мрежата": lam0["E на ръба"],
                "дял на зададената кривина по E": LAMBDA_E / (LAMBDA_E - c["E²"]) if c["E²"] < 0 else np.nan})
    return row


PERIODS, MIN_OUTLET_PAIRS = 4, 500   # само за проверките


def heterogeneity_check(res: Result, model: pd.DataFrame, alpha: float) -> None:
    """Повърхността поотделно по четвъртини от периода (по дата на видеото) и по медии (само за проверките).

    E, Δ и A са от целия модел, за да са коефициентите и оптимумът в същите единици.
    """
    pub = pd.to_datetime(model["yt_published"], utc=True)
    q = pd.qcut(pub.rank(method="first"), PERIODS, labels=False).to_numpy()
    rows = [dict(_fit_subset(model, "всички"), разрез="всички")]
    for k in range(PERIODS):
        s = q == k
        rows.append(dict(_fit_subset(model[s], f"{k + 1}: {pub[s].min():%Y-%m} – {pub[s].max():%Y-%m}"), разрез="период"))
    for name, g in model.groupby("медия", sort=True):
        if len(g) >= MIN_OUTLET_PAIRS:
            rows.append(dict(_fit_subset(g, name), разрез="медия"))
    t = pd.DataFrame(rows)
    t = t[["разрез"] + [c for c in t.columns if c != "разрез"]]
    res.check_table("Повърхността по периоди и по медии", t)
    base = t.iloc[0]
    # без медиите, при които β(E) е значим с обратен знак (не по име – както ги намира разбивката по медии)
    outl = t[t["разрез"] == "медия"]
    opp = outl[(np.sign(outl["B E"]) != np.sign(base["B E"])) & (outl["Sig. (HC3) E"] < alpha)]["извадка"].tolist()
    if opp:
        keep = ~model["медия"].isin(opp).to_numpy()
        rows2 = [dict(_fit_subset(model[keep], "цял период"), изключени=", ".join(opp))]
        for k in range(PERIODS):
            s = keep & (q == k)
            rows2.append(dict(_fit_subset(model[s], f"{k + 1}: {pub[q == k].min():%Y-%m} – {pub[q == k].max():%Y-%m}"),
                              изключени=", ".join(opp)))
        t2 = pd.DataFrame(rows2)
        res.check_table("Повърхността без медиите с обратен знак на β(E)", t2)
        whole, per = t2.iloc[0], t2.iloc[1:]
        res.check_metric("без медиите с обратен знак: изключени медии", float(len(opp)))
        res.check_metric("без медиите с обратен знак: изключени двойки", float((~keep).sum()))
        res.check_metric("без медиите с обратен знак: β(E)", float(whole["B E"]))
        res.check_metric("без медиите с обратен знак: Sig. (HC3) на E²", float(whole["Sig. (HC3) E²"]))
        res.check_metric("без медиите с обратен знак: оптимален E", float(whole["оптимален E"]))
        res.check_metric("без медиите с обратен знак: четвъртини с β(E) със знака на целия модел",
                         float((np.sign(per["B E"]) == np.sign(base["B E"])).sum()))
        res.check_metric("без медиите с обратен знак: четвъртини с β(E) значим с обратен знак",
                         float(((np.sign(per["B E"]) != np.sign(base["B E"])) & (per["Sig. (HC3) E"] < alpha)).sum()))
    for kind, label in (("период", "периоди"), ("медия", "медии")):
        s = t[t["разрез"] == kind]
        res.check_metric(f"{label}: брой", float(len(s)))
        for term in ("E", "Δ"):
            same = np.sign(s[f"B {term}"]) == np.sign(base[f"B {term}"])
            res.check_metric(f"{label}: β({term}) със знака на целия модел", float(same.sum()))
            res.check_metric(f"{label}: β({term}) значим със знака на целия модел",
                             float((same & (s[f"Sig. (HC3) {term}"] < alpha)).sum()))
            res.check_metric(f"{label}: β({term}) значим с обратен знак",
                             float((~same & (s[f"Sig. (HC3) {term}"] < alpha)).sum()))


def pair_quality_check(res: Result, model: pd.DataFrame, data, alpha: float) -> None:
    """C2 без съмнителните двойки уеб ↔ YouTube (критериите от проверката на A2; само за проверките).

    Съмнителни са неидентичните двойки с TF-IDF под 99-ия персентил на случайни двойки от
    същата медия (толкова общи думи, колкото случайна двойка) и двойките с различни дати в
    двете заглавия. TF-IDF и прагът се смятат върху всички свързани двойки, както в A2.
    """
    from ..text import tfidf_pair_similarity
    from .a2_tfidf_pairs import date_mismatch, load_pairs, tfidf_null_quantile
    cfg = data.cfg.raw["tfidf"]
    pairs = load_pairs(data)
    pairs["близост TF-IDF"], *_ = tfidf_pair_similarity(pairs["web_title"].tolist(), pairs["yt_title"].tolist(), cfg)
    t99 = tfidf_null_quantile(pairs, cfg, data.cfg.seed)
    m = model.assign(yt_id=model["yt_id"].astype(str), pub_id=model["pub_id"].astype(str)) \
        .merge(pairs[["yt_id", "pub_id", "близост TF-IDF"]], on=["yt_id", "pub_id"], how="left")
    if m["близост TF-IDF"].isna().any():
        res.check_note(f"C2: {int(m['близост TF-IDF'].isna().sum())} двойки нямат TF-IDF; не се броят за съмнителни.")
    lexical = (~m["идентично"].astype(bool)) & (m["близост TF-IDF"] < t99)
    dates = date_mismatch(m["web_title"].astype(str), m["yt_title"].astype(str))
    rows = [_fit_subset(m, "всички (основният модел)"),
            _fit_subset(m[~lexical], "без двойките с толкова общи думи, колкото случайни"),
            _fit_subset(m[~dates], "без двойките с различни дати"),
            _fit_subset(m[~lexical & ~dates], "без двете групи"),
            _fit_subset(m[m["идентично"].astype(bool)], "само идентични заглавия"),
            _fit_subset(m[lexical], "само двойките с толкова общи думи, колкото случайни")]
    t = pd.DataFrame(rows)
    res.check_table("Оптимум без съмнителните двойки", t)
    res.check_table("Съмнителни двойки по медии", m.assign(**{"толкова общи думи, колкото случайни": lexical,
                                                              "различни дати": dates})
                    .groupby("медия", sort=True)[["толкова общи думи, колкото случайни", "различни дати"]]
                    .agg(["sum", "mean"]).set_axis(["като случайни", "дял като случайни", "различни дати",
                                                    "дял различни дати"], axis=1).reset_index())
    both = t[t["извадка"] == "без двете групи"].iloc[0]
    res.check_metric("двойки с толкова общи думи, колкото случайни (критерий от A2)", float(lexical.sum()))
    res.check_metric("двойки с различни дати (критерий от A2)", float(dates.sum()))
    res.check_metric("99-и персентил на нулевото (TF-IDF), както в A2", t99)
    res.check_metric("без съмнителните двойки: оптимален E", float(both["оптимален E"]))
    res.check_metric("без съмнителните двойки: Sig. (HC3) на E²", float(both["Sig. (HC3) E²"]))
    res.check_metric("без съмнителните двойки: R²", float(both["R Square"]))
    res.check_metric("без съмнителните двойки: дял на зададената кривина по E", float(both["дял на зададената кривина по E"]))
    res.check_metric("без съмнителните двойки: E* при λ_E = 0 на ръба", float(both["E* при λ_E = 0 на ръба на мрежата"]))


@register
class CognitiveCapital(Experiment):
    id = "C2"
    title = "Функция на когнитивния капитал"
    question = ("Къде е балансът между кратковременното внимание и дългосрочния марков капитал "
                "при зададена цена на интензитета и на дисонанса?")
    method = "Множествена линейна регресия с квадратични членове и взаимодействие"
    v1_method = "Квадратична повърхност A(E, Δ), оценена с OLS и робастни грешки HC3"
    v1_module = "attentionlab/experiments/c2_capital.py"

    def run(self, data, **params) -> Result:
        res = Result()
        pairs = data.read("dissonance", sample=False)
        for c in ("pub_id", "медия"):
            pairs[c] = pairs[c].astype(str)
        frame = pairs.dropna(subset=["views", "Δ дисонанс"]).copy()

        # готовите признаци на уеб заглавията
        ids = frame["pub_id"].unique().tolist()
        scale_columns = list(dict.fromkeys(c for cols in SCALES.values() for c in cols))
        web = ds.dataset(data.path("frame"), format="parquet").to_table(
            columns=["item_id"] + scale_columns,
            filter=(ds.field("platform") == "web") & ds.field("item_id").isin(ids)).to_pandas()
        web["item_id"] = web["item_id"].astype(str)
        web = web.drop_duplicates("item_id").set_index("item_id")
        feats = web.reindex(frame["pub_id"].to_numpy())
        missing = int(feats[INTENSITY[0]].isna().sum())
        raw = feats[INTENSITY].fillna(0.0).set_axis(frame.index)
        z = (raw - raw.mean()) / raw.std().replace(0, np.nan)
        frame["E"] = z.mean(axis=1)
        frame["Δ"] = (frame["Δ дисонанс"] - frame["Δ дисонанс"].mean()) / frame["Δ дисонанс"].std()
        frame["log_гледания"] = np.log1p(frame["views"])
        frame["A"] = residualize(frame)
        model = frame.dropna(subset=["E", "Δ", "A"]).copy()

        X = pd.DataFrame({"E": model["E"], "Δ": model["Δ"], "E²": model["E"] ** 2,
                          "Δ²": model["Δ"] ** 2, "E×Δ": model["E"] * model["Δ"]})
        fit = stats.regression(X, model["A"])
        coef = {"(Constant)": fit.intercept, **dict(zip(fit.names, fit.b))}

        ge = np.linspace(model["E"].quantile(0.02), model["E"].quantile(0.98), 120)
        gd = np.linspace(model["Δ"].quantile(0.02), model["Δ"].quantile(0.98), 120)
        me, md = np.meshgrid(ge, gd)
        net = surface(coef, me, md) - (LAMBDA_E * me**2 + LAMBDA_D * md**2)
        best = np.unravel_index(np.argmax(net), net.shape)
        opt_e, opt_d, opt_n = float(me[best]), float(md[best]), float(net[best])
        # стационарната точка от първите производни (линейна система 2×2)
        a = np.array([[2 * (coef["E²"] - LAMBDA_E), coef["E×Δ"]], [coef["E×Δ"], 2 * (coef["Δ²"] - LAMBDA_D)]])
        st = np.linalg.solve(a, -np.array([coef["E"], coef["Δ"]])) if abs(np.linalg.det(a)) > 1e-12 else (np.nan, np.nan)

        res.table("Model Summary", fit.model_summary())
        res.table("ANOVA", fit.anova())
        res.table("Coefficients", fit.coefficients())
        res.table("Оптимум", pd.DataFrame({
            "показател": ["оптимален E (SD)", "оптимален Δ (SD)", "нетна стойност N", "стационарна точка E",
                          "стационарна точка Δ", "персентил на E* сред публикациите",
                          "персентил на Δ* сред публикациите", "λ_E (допускане)", "λ_Δ (допускане)"],
            "стойност": [opt_e, opt_d, opt_n, float(st[0]), float(st[1]),
                         float((model["E"] <= opt_e).mean()), float((model["Δ"] <= opt_d).mean()), LAMBDA_E, LAMBDA_D]}))
        res.metric("оптимален E", opt_e)
        res.metric("оптимален Δ", opt_d)
        res.metric("нетна стойност", opt_n)
        res.metric("R² на A(E, Δ)", fit.r2)
        res.metric("двойки", float(len(model)))

        # ---- зоната около оптимума (добавка от 24.11.2026) ----
        threshold = opt_n - ZONE_SHARE * abs(opt_n) if opt_n != 0 else -ZONE_SHARE
        inside = net >= threshold
        e_all, d_all = model["E"].to_numpy(float), model["Δ"].to_numpy(float)
        n_all = surface(coef, e_all, d_all) - (LAMBDA_E * e_all**2 + LAMBDA_D * d_all**2)
        zone = {"E от": float(me[inside].min()), "E до": float(me[inside].max()),
                "Δ от": float(md[inside].min()), "Δ до": float(md[inside].max())}
        floor_e = float(e_all.min())
        in_box = ((e_all >= zone["E от"]) & (e_all <= zone["E до"]) & (d_all >= zone["Δ от"]) & (d_all <= zone["Δ до"]))
        zone_rows = [("зона E: от", zone["E от"]), ("зона E: до", zone["E до"]), ("зона Δ: от", zone["Δ от"]),
                     ("зона Δ: до", zone["Δ до"]), ("дял от площта на мрежата в зоната", float(inside.mean())),
                     ("дял на публикациите в зоната (правоъгълник)", float(in_box.mean())),
                     ("дял на публикациите в зоната (N в рамките на 5 %)", float((n_all >= threshold).mean())),
                     ("под на скалата E (SD, без нито един маркер)", floor_e),
                     ("дял на публикациите на пода", float((e_all <= floor_e + 1e-9).mean())),
                     ("мрежа: E от", float(ge[0])), ("мрежа: E до", float(ge[-1])),
                     ("мрежа: Δ от", float(gd[0])), ("мрежа: Δ до", float(gd[-1]))]
        res.table("Зона около оптимума", pd.DataFrame(zone_rows, columns=["показател", "стойност"]))
        for name, value in zone_rows[:9]:
            res.metric(name, value)

        # ---- чувствителност на оптимума към λ (добавка от 24.11.2026; мрежата на вариант 1) ----
        sens_rows = []
        for le in SENS_E:
            for ld in SENS_D:
                grid_net = surface(coef, me, md) - (le * me**2 + ld * md**2)
                b = np.unravel_index(np.argmax(grid_net), grid_net.shape)
                st_e, st_d = stationary(coef, le, ld)
                sens_rows.append({"λ_E": le, "λ_Δ": ld, "оптимален E": float(me[b]), "оптимален Δ": float(md[b]),
                                  "N в оптимума": float(grid_net[b]),
                                  "на ръба на мрежата": bool(me[b] >= ge[-2] or me[b] <= ge[1]),   # правилото на вариант 1
                                  "аналитичен E*": st_e, "аналитичен Δ*": st_d,
                                  "знаменател |β(E²)| + λ_E": abs(coef["E²"]) + le,
                                  "дял на допускането": le / (abs(coef["E²"]) + le) if abs(coef["E²"]) + le > 0 else np.nan})
        sensitivity = pd.DataFrame(sens_rows)
        res.table("Чувствителност на оптимума", sensitivity)
        inner = sensitivity[~sensitivity["на ръба на мрежата"]]
        if len(inner):
            res.metric("чувствителност: комбинации с вътрешен оптимум", float(len(inner)))
            res.metric("чувствителност: най-малък оптимален E (вътрешни)", float(inner["оптимален E"].min()))
            res.metric("чувствителност: най-голям оптимален E (вътрешни)", float(inner["оптимален E"].max()))
        res.metric("аналитичен E* при λ_E = 0", stationary(coef, 0.0, LAMBDA_D)[0])
        res.metric("аналитичен Δ* при λ_Δ = 0", stationary(coef, LAMBDA_E, 0.0)[1])
        res.metric("дял на допускането в знаменателя (λ_E от метода)", LAMBDA_E / (abs(coef["E²"]) + LAMBDA_E))

        # ---- скалите на интензитета (добавка от 24.11.2026) ----
        scale_rows, scores = [], {}
        for name, cols in SCALES.items():
            raw_s = feats[cols].fillna(0.0).set_axis(frame.index)
            scores[name] = scale_score(raw_s)
            scale_rows.append({"скала": name, "съставки": len(cols),
                               "дял на пода (без нито един маркер)": float((raw_s.abs().sum(axis=1) == 0).mean()),
                               "с ≥ 2 маркера": float(((raw_s != 0).sum(axis=1) >= 2).mean())})
        for row in scale_rows:
            alt = frame.assign(E=scores[row["скала"]]).dropna(subset=["E", "Δ", "A"])
            row["корелация с избраната E"] = float(scores[row["скала"]].corr(scores[CHOSEN_SCALE]))
            c_alt, f_alt = fit_surface(alt["E"], alt["Δ"], alt["A"])
            o = grid_optimum(c_alt, alt["E"].to_numpy(float), alt["Δ"].to_numpy(float), LAMBDA_E, LAMBDA_D)
            row.update({"N": len(alt), "R² на A(E, Δ)": f_alt.r2, "β(E²)": c_alt["E²"], "Sig. β(E²)": float(f_alt.p[f_alt.names.index("E²")]),
                        "оптимален E (SD)": o["E"], "оптимален Δ (SD)": o["Δ"], "E на ръба на мрежата": o["E на ръба"]})
        scales = pd.DataFrame(scale_rows)
        res.table("Скала на интензитета", scales)
        for _, r in scales.iterrows():
            res.metric(f"оптимален E · скала „{r['скала']}“", float(r["оптимален E (SD)"]))
            res.metric(f"R² на A(E, Δ) · скала „{r['скала']}“", float(r["R² на A(E, Δ)"]))
        if data.checks:
            # проверка след пилота: грешки HC3, чувствителност към λ, неопределеност на оптимума
            hc3 = hc3_table(X, model["A"], data.cfg.alpha)
            res.check_table("Coefficients с грешки HC3", hc3)
            e_obs, d_obs = model["E"].to_numpy(float), model["Δ"].to_numpy(float)
            sens = []
            for le in SENS_E:
                for ld in SENS_D:
                    o = grid_optimum(coef, e_obs, d_obs, le, ld)
                    sens.append({"λ_E": le, "λ_Δ": ld, "оптимален E": o["E"], "оптимален Δ": o["Δ"], "N в оптимума": o["N"],
                                 "E на ръба на мрежата": o["E на ръба"], "стационарна точка E": o["стационарна E"],
                                 "персентил на E*": float((e_obs <= o["E"]).mean())})
            sens = pd.DataFrame(sens)
            res.check_table("Чувствителност на оптимума към λ", sens)
            floor = float(e_obs.min())
            curv = pd.DataFrame({"ос": ["E", "Δ"], "оценена кривина β (квадратичен член)": [coef["E²"], coef["Δ²"]],
                                 "зададена кривина λ": [LAMBDA_E, LAMBDA_D]})
            curv["обща кривина β − λ"] = curv["оценена кривина β (квадратичен член)"] - curv["зададена кривина λ"]
            curv["дял на зададената"] = curv["зададена кривина λ"] / -curv["обща кривина β − λ"]
            curv["Sig. (HC3) на β"] = hc3.set_index("член").loc[["E²", "Δ²"], "Sig. (HC3)"].to_numpy()
            res.check_table("Кривина: оценена и зададена", curv)
            boot = bootstrap_optimum(model, data.cfg.seed)
            res.check_table("Неопределеност на оптимума (бутстрап)", boot)
            res.check_metric("значими членове (HC3)", float((hc3["Sig. (HC3)"] < data.cfg.alpha).sum()))
            res.check_metric("членове със сменена значимост (класически срещу HC3)", float(hc3["значимостта се сменя"].sum()))
            res.check_metric("дял на зададената кривина по E", float(curv.loc[0, "дял на зададената"]))
            res.check_metric("дял на зададената кривина по Δ", float(curv.loc[1, "дял на зададената"]))
            res.check_metric("дял на публикациите на пода на E", float((e_obs <= floor + 1e-9).mean()))
            res.check_metric("оптимален E при λ_E = 0 на ръба на мрежата",
                       float(sens.loc[sens["λ_E"] == 0, "E на ръба на мрежата"].all()))
            for _, r in boot.iterrows():
                res.check_metric(f"E* 2,5 % (бутстрап {r['бутстрап']})", float(r["E* 2,5 %"]))
                res.check_metric(f"E* 97,5 % (бутстрап {r['бутстрап']})", float(r["E* 97,5 %"]))
                res.check_metric(f"дял с β(E) > 0 (бутстрап {r['бутстрап']})", float(r["дял с β(E) > 0"]))
            # ---- проверка след пилота: без съмнителните двойки (критериите от A2) ----
            pair_quality_check(res, model, data, data.cfg.alpha)
            # ---- проверка след пилота: по периоди и по медии ----
            heterogeneity_check(res, model, data.cfg.alpha)
        res.dataset = model[["yt_id", "pub_id", "медия", "views", "age_days", "Δ дисонанс", "E", "Δ", "A"]]
        if missing:
            res.note(f"За {missing} двойки уеб публикацията не е намерена в основната таблица; "
                     "признаците им са приети за нула, както при липсващ признак във вариант 1.")
        if data.sample:
            res.note("Таблицата с двойки е малка: и при проба се използват всички двойки.")
        res.note("Депрециацията D не се оценява от данните, а се задава; оптимумът е условен спрямо λ.")
        res.note("Зоната, чувствителността и сравнението на скалите следват от оценените коефициенти и от зададените λ; "
                 "в таблицата за чувствителността редовете „на ръба на мрежата“ са граница на търсенето, а не оптимум.")
        res.note("Обясненият дял от вариацията е малък: изводът е за формата на повърхността и за "
                 "посоката на ефектите, не за сила на предсказването.")
        return res
