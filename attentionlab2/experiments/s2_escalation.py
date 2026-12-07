"""S2 – Ескалация на стратегиите за внимание във времето (моделиране на тренд).

Извадка и дефиниции: `s02_escalation.py` на вариант 1.
  * платформа: уеб (60 месеца); конструктните индекси са стандартизирани върху цялата таблица;
  * месечна средна по публикации; месеци с под 30 % от медианния обем отпадат;
  * наклонът се изразява като промяна за година в стандартни отклонения (наклон × 12).
Метод: линеен тренд по месеци с класически стандартни грешки (във вариант 1 –
същият наклон, но с грешки по Newey-West). Автокорелацията се показва със
статистиката на Durbin-Watson, а до основната таблица стои трендът върху
сезонно изчистения ред (адитивна сезонна декомпозиция, период 12).

Проверка, добавена след пилота (22.11.2026; не е избрана предварително):
трендът се оценява и с AR(1) грешки (итеративен Prais-Winsten, процедурата
Autoregression в SPSS), с Benjamini-Hochberg както в основната таблица. Поводът
е, че в пилота класическите грешки дават 2 възходящи и 5 низходящи значими
тренда срещу 1 и 4 във вариант 1, при едни и същи наклони, а остатъците са
силно автокорелирани. Основната таблица и метриките ѝ не са променени.
Към същата таблица (22.11.2026, по-късно): p-стойностите с Newey-West с 12 лага
(както във вариант 1) и с обичайния брой лагове floor(4·(n/100)^(2/9)), всяка със
своя BH – за да се види дали разликата идва от броя лагове на вариант 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..constructs import cell_means, construct_names, monthly_cells, monthly_means

MIN_MONTHS_OUTLET = 18


def _nw_p(y: np.ndarray, lags: int) -> float:
    """p на наклона с грешки Newey-West при зададен брой лагове (само за проверките)."""
    import statsmodels.api as sm
    X = sm.add_constant(np.arange(len(y), dtype=float))
    return float(sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags}).pvalues[1])


def per_outlet_check(res: Result, per: pd.DataFrame, series: list[np.ndarray], alpha: float) -> None:
    """Трендовете по медии при Newey-West (12 лага и обичаен брой) и при AR(1) грешки, всеки с BH (само за проверките)."""
    from .. import checks_stats
    t = per[["медия", "конструкт", "месеци", "промяна за година (SD)", "Durbin-Watson", "Sig.", "значимо"]].rename(
        columns={"Sig.": "Sig. класически", "значимо": "значимо след BH: класически"}).copy()
    lags = [int(np.floor(4 * (len(y) / 100) ** (2 / 9))) for y in series]
    t["Sig. Newey-West, 12 лага (както във вариант 1)"] = [_nw_p(y, 12) for y in series]
    t["лагове (обичайно правило)"] = lags
    t["Sig. Newey-West, обичайно правило"] = [_nw_p(y, L) for y, L in zip(series, lags)]
    pw = [checks_stats.prais_winsten(y) for y in series]
    t["ρ (AR1)"] = [r["rho"] for r in pw]
    t["Sig. AR(1) грешки (Prais-Winsten)"] = [r["p"] for r in pw]
    keys = {"Newey-West, 12 лага": "Sig. Newey-West, 12 лага (както във вариант 1)",
            "Newey-West, обичайно правило": "Sig. Newey-West, обичайно правило",
            "AR(1) грешки": "Sig. AR(1) грешки (Prais-Winsten)"}
    for key, col in keys.items():
        t[f"значимо след BH: {key}"] = stats.benjamini_hochberg(t[col], alpha)["значимо"].to_numpy()
    res.check_table("Тренд по медии при различни грешки", t)
    up = t["промяна за година (SD)"] > 0
    for key in ["класически"] + list(keys):
        sig = t[f"значимо след BH: {key}"].astype(bool)
        res.check_metric(f"по медии: значими възходящи ({key})", float((sig & up).sum()))
        res.check_metric(f"по медии: значими низходящи ({key})", float((sig & ~up).sum()))
    base = t["значимо след BH: Newey-West, 12 лага"].astype(bool)
    cl = t["значимо след BH: класически"].astype(bool)
    res.check_metric("по медии: значими само при класически грешки (не при Newey-West, 12 лага)", float((cl & ~base).sum()))
    res.check_metric("по медии: значими само при Newey-West, 12 лага (не при класически)", float((base & ~cl).sum()))


def trend_row(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 6:
        return {"месеци": values.size, "промяна за година (SD)": np.nan, "t": np.nan, "Sig.": np.nan,
                "R Square": np.nan, "Durbin-Watson": np.nan}
    tr = stats.trend_with_diagnostics(values)
    return {"месеци": values.size, "промяна за година (SD)": tr["slope"] * 12.0, "t": tr["t"],
            "Sig.": tr["p"], "R Square": tr["r2"], "Durbin-Watson": tr["dw"]}


@register
class Escalation(Experiment):
    id = "S2"
    title = "Ескалация на стратегиите за внимание във времето"
    question = "Засилват ли се във времето сигналите за привличане на внимание?"
    method = "Моделиране на линеен тренд по месеци; сезонна декомпозиция; Benjamini-Hochberg"
    v1_method = "OLS тренд върху месечните средни със стандартни грешки по Newey-West"
    v1_module = "attentionlab/experiments/s02_escalation.py"
    defaults = {"platform": "web"}

    def run(self, data, platform: str = "web", **params) -> Result:
        res = Result()
        alpha = data.cfg.alpha
        cells = monthly_cells(data)
        sub = cells[cells["platform"] == platform]
        constructs = [c for c in construct_names(cells) if sub[f"{c}|брой"].sum() > 0]
        monthly = monthly_means(sub, constructs)
        monthly = monthly[monthly["n"] >= monthly["n"].median() * 0.3]

        rows, seas_rows, ar_rows = [], [], []
        for c in constructs:
            y = monthly[c].to_numpy(float)
            rows.append({"конструкт": c, **trend_row(y)})
            if data.checks:
                # проверка след пилота: тренд с AR(1) грешки (методът е извън списъка на познатите)
                from .. import checks_stats
                yf = y[np.isfinite(y)]
                pw = checks_stats.prais_winsten(yf)
                pw1 = checks_stats.prais_winsten(yf[1:])
                ml = checks_stats.ar1_trend_ml(yf)
                lags = int(np.floor(4 * (len(yf) / 100) ** (2 / 9)))
                nw = {"Sig. Newey-West, 12 лага (както във вариант 1)": _nw_p(yf, 12),
                      "лагове (обичайно правило)": lags, "Sig. Newey-West, обичайно правило": _nw_p(yf, lags)}
                ar_rows.append({**nw,"конструкт": c, "месеци": pw["n"], "промяна за година (SD)": pw["slope"] * 12.0,
                                "Std. Error (за година)": pw["se"] * 12.0, "t": pw["t"], "df": pw.get("df", np.nan),
                                "Sig.": pw["p"], "ρ (AR1)": pw["rho"], "Durbin-Watson след преобразуването": pw["dw"],
                                "итерации": pw["iterations"], "сходимост": pw["converged"],
                                "Sig. без първия месец": pw1["p"],
                                "промяна за година, точна ML (SD)": ml["slope"] * 12.0, "Sig. точна ML": ml["p"]})
            dec = stats.seasonal_decomposition(y[np.isfinite(y)])
            if dec["ok"]:
                seas_rows.append({"конструкт": c, **trend_row(dec["adjusted"]),
                                  "размах на сезонността (SD)": float(np.ptp(dec["seasonal"]))})
        overall = pd.DataFrame(rows)
        bh = stats.benjamini_hochberg(overall["Sig."], alpha)
        overall["Sig. (BH)"], overall["значимо"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
        res.table("Обобщен тренд по конструкти", overall)
        if seas_rows:
            seas = pd.DataFrame(seas_rows)
            bh = stats.benjamini_hochberg(seas["Sig."], alpha)
            seas["Sig. (BH)"], seas["значимо"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
            res.table("Тренд върху сезонно изчистения ред", seas)
        if data.checks:
            ar = pd.DataFrame(ar_rows)
            bh = stats.benjamini_hochberg(ar["Sig."], alpha)
            ar["Sig. (BH)"], ar["значимо"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
            ar["значимо с класически грешки"] = overall["значимо"].to_numpy()
            for col, key in (("Sig. Newey-West, 12 лага (както във вариант 1)", "Newey-West, 12 лага"),
                             ("Sig. Newey-West, обичайно правило", "Newey-West, обичайно правило")):
                ar[f"значимо след BH: {key}"] = stats.benjamini_hochberg(ar[col], alpha)["значимо"].to_numpy()
            # колоните на Newey-West – след основните колони на таблицата
            nw_cols = [c for c in ar.columns if "Newey-West" in c or c == "лагове (обичайно правило)"]
            ar = ar[[c for c in ar.columns if c not in nw_cols] + nw_cols]
            res.check_table("Тренд с AR(1) грешки (Prais-Winsten)", ar)
            for key, label in (("Newey-West, 12 лага", "Newey-West, 12 лага (както във вариант 1)"),
                               ("Newey-West, обичайно правило", "Newey-West, обичаен брой лагове")):
                sig = ar[f"значимо след BH: {key}"].astype(bool)
                res.check_metric(f"значими възходящи ({label})", float((sig & (ar["промяна за година (SD)"] > 0)).sum()))
                res.check_metric(f"значими низходящи ({label})", float((sig & (ar["промяна за година (SD)"] < 0)).sum()))
            res.check_metric("значими възходящи (AR(1) грешки)", float((ar["значимо"] & (ar["промяна за година (SD)"] > 0)).sum()))
            res.check_metric("значими низходящи (AR(1) грешки)", float((ar["значимо"] & (ar["промяна за година (SD)"] < 0)).sum()))
            res.check_metric("значимостта се сменя при AR(1) грешки", float((ar["значимо"] != ar["значимо с класически грешки"]).sum()))
            if not ar["сходимост"].all():
                res.check_note("Prais-Winsten не достигна сходимост при: " + ", ".join(ar.loc[~ar["сходимост"], "конструкт"]) + ".")
        res.table("Месечни средни", monthly.reset_index())

        # тренд поотделно за всяка медия
        means = cell_means(sub, constructs)
        out_rows, out_series = [], []
        for outlet, g in means.groupby("медия", sort=True):
            g = g.sort_values("месец")
            for c in constructs:
                series = g[c].dropna()
                if len(series) < MIN_MONTHS_OUTLET:
                    continue
                out_rows.append({"медия": outlet, "конструкт": c, **trend_row(series.to_numpy())})
                out_series.append(series.to_numpy(float))
        if out_rows:
            per = pd.DataFrame(out_rows)
            bh = stats.benjamini_hochberg(per["Sig."], alpha)
            per["Sig. (BH)"], per["значимо"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
            res.table("Тренд по медии", per)
            if data.checks:
                # проверка след пилота: трендовете по медии при различни грешки
                per_outlet_check(res, per, out_series, alpha)

        up = overall[overall["значимо"] & (overall["промяна за година (SD)"] > 0)]
        down = overall[overall["значимо"] & (overall["промяна за година (SD)"] < 0)]
        res.metric("месеци", float(len(monthly)))
        res.metric("значими възходящи", float(len(up)))
        res.metric("значими низходящи", float(len(down)))
        res.metric("проверени конструкти", float(len(constructs)))
        if seas_rows:
            res.metric("значими възходящи (сезонно изчистен ред)",
                       float((seas["значимо"] & (seas["промяна за година (SD)"] > 0)).sum()))
            res.metric("значими низходящи (сезонно изчистен ред)",
                       float((seas["значимо"] & (seas["промяна за година (SD)"] < 0)).sum()))
        res.dataset = monthly.reset_index()
        res.note(f"Платформа: {platform}. Наклоните са същата величина като във вариант 1; "
                 "различават се само стандартните грешки (класически тук, Newey-West там).")
        res.note("Durbin-Watson далеч под 2 означава положителна автокорелация: класическата "
                 "p-стойност тогава е занижена и значимостта се чете предпазливо.")
        return res
