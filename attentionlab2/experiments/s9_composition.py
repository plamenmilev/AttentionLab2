"""S9 – Състав или поведение: тренд на общата средна и на двете ѝ съставки.

Извадка и дефиниции: `s09_composition.py` на вариант 1.
  * поотделно за уеб, Facebook и YouTube, и за агрегатите от Meta Content Library;
  * медии с поне 18 месеца, в които имат поне 30 публикации;
  * клетка под 30 публикации получава средното равнище на медията;
  * общата месечна средна е претеглена сума M(t) = Σ wᵢ(t)·xᵢ(t), където xᵢ(t) е
    средната на медия i, а wᵢ(t) – делът ѝ в обема за месеца. От нея се строят два реда:
        при постоянни дялове:   Σ w̄ᵢ·xᵢ(t)  – медиите се променят, дяловете са средните им;
        при постоянни равнища:  Σ x̄ᵢ·wᵢ(t)  – дяловете се променят, равнищата са средните им.
    Първият показва промяната в начина на писане (поведение), вторият – разместването
    на дяловете между медиите (състав).
Метод: моделиране на линеен тренд (класически стандартни грешки) върху всеки от
трите реда; наклонът е изразен като промяна за година. Редовете и наклоните са
същите величини като във вариант 1; различава се само преценката на значимостта
(там грешките са по Newey-West). Значимостта на общия тренд е с корекция на
Benjamini-Hochberg. До нея стои статистиката на Durbin-Watson.

Решение на автора от 22.11.2026: индексният метод, използван в пилота, не се
приема за познат. Той и проверката с различна дължина на периодите остават само
като проверки (--checks) и не са резултати на вариант 2.

Проверка, добавена след пилота (22.11.2026; не е избрана предварително):
значимостта на общия тренд при различни стандартни грешки – класически (основният
метод), Newey-West с 12 лага (както във вариант 1), Newey-West с обичайния брой
лагове и AR(1) грешки (Prais-Winsten), всяка с корекция на Benjamini-Hochberg.
Поводът е, че значимостта се различава в двата варианта при 4 от 31 двойки.
Основните таблици и метрики не са променени.

Още една проверка (22.11.2026; не е избрана предварително): третата част на
разлагането. Общият наклон е поведение + състав + взаимодействие (съвместното
движение на дяловете и равнищата); за всяка двойка се дава взаимодействието, делът
на трите части и дали съставът сам обръща посоката (|състав| > |поведение| при
обратен знак). Етикетът на вариант 1 и основната таблица не са променени.
Към нея: колко от двойките с „преобладаващ състав“ (дефиницията на вариант 1) имат
състава като най-голямата от трите части; и сравнение на двата пътя за Facebook
(изнесените таблици и агрегатите от Meta Content Library) по корелация на
месечните редове и по знак на наклоните.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..constructs import cell_means, construct_names, monthly_cells

MIN_MONTHS, MIN_ROWS = 18, 30
NW_LAGS_V1 = 12                            # вариант 1: maxlags = 12 при всяка дължина на реда (само за проверките)
EXTERNAL = "facebook (Content Library)"
EXTERNAL_NAMES = {"натоварване": "когнитивно натоварване", "възбуда": "емоционална възбуда"}
PERIOD = 12                                # само за проверките с индексния метод
SENSITIVITY_PERIODS = (6, 9, 12, 18, 24)   # само за проверките


def _slope(values) -> dict:
    """Линеен тренд на месечен ред: наклон за година, значимост, Durbin-Watson."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 6:
        return {"наклон": np.nan, "p": np.nan, "dw": np.nan}
    tr = stats.trend_with_diagnostics(values)
    return {"наклон": tr["slope"] * 12.0, "p": tr["p"], "dw": tr["dw"]}


def significance_check(series: pd.DataFrame, dec: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Значимост на общия тренд при различни стандартни грешки (само за проверките).

    Върху същия ред „обща средна“ и същия наклон: класически грешки (основният метод),
    Newey-West с 12 лага (както във вариант 1, `_slope_per_year`), Newey-West с обичайния
    брой лагове floor(4·(n/100)^(2/9)) и AR(1) грешки (Prais-Winsten). Всяка колона с p
    има своя корекция на Benjamini-Hochberg по всички двойки.
    """
    import statsmodels.api as sm
    from .. import checks_stats
    rows = []
    for _, r in dec.iterrows():
        s = series[(series["платформа"] == r["платформа"]) & (series["конструкт"] == r["конструкт"])]
        y = s["обща средна"].to_numpy(float)
        y = y[np.isfinite(y)]
        n = len(y)
        X = sm.add_constant(np.arange(n, dtype=float))
        ols = sm.OLS(y, X).fit()
        nw12 = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS_V1})
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
        nwl = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        pw = checks_stats.prais_winsten(y)
        rows.append({"платформа": r["платформа"], "конструкт": r["конструкт"], "месеци": n,
                     "общ наклон (SD/год)": r["общ наклон (SD/год)"],
                     "Durbin-Watson": r["Durbin-Watson (общ)"], "ρ (AR(1))": pw["rho"],
                     "Sig. класически": ols.pvalues[1],
                     f"Sig. Newey-West, {NW_LAGS_V1} лага (както във вариант 1)": nw12.pvalues[1],
                     f"грешка Newey-West {NW_LAGS_V1} / класическа": nw12.bse[1] / ols.bse[1],
                     "лагове (обичайно правило)": lags,
                     "Sig. Newey-West, обичайно правило": nwl.pvalues[1],
                     "Sig. AR(1) грешки (Prais-Winsten)": pw["p"],
                     "съставът обръща посоката": bool(r["съставът обръща посоката"])})
    out = pd.DataFrame(rows)
    for col, key in (("Sig. класически", "класически"),
                     (f"Sig. Newey-West, {NW_LAGS_V1} лага (както във вариант 1)", f"Newey-West, {NW_LAGS_V1} лага"),
                     ("Sig. Newey-West, обичайно правило", "Newey-West, обичайно правило"),
                     ("Sig. AR(1) грешки (Prais-Winsten)", "AR(1) грешки")):
        bh = stats.benjamini_hochberg(out[col], alpha)
        out[f"значимо след BH: {key}"] = bh["значимо"].to_numpy()
    return out


def interaction_check(dec: pd.DataFrame, sig: pd.DataFrame) -> pd.DataFrame:
    """Трите части на общия наклон: поведение, състав и взаимодействие (само за проверките).

    Взаимодействието е остатъкът общ − поведение − състав: съвместното движение на дяловете
    и равнищата. Етикетът на вариант 1 („обръща посоката“: общият наклон е с друг знак от
    поведенческия) не различава дали обръщането идва от състава или от взаимодействието;
    „съставът сам обръща посоката“ изисква |състав| > |поведение| при обратен знак.
    """
    t = dec[["платформа", "конструкт", "общ наклон (SD/год)", "поведенчески", "съставов",
             "дял на състава", "съставът обръща посоката"]].copy()
    t["взаимодействие"] = t["общ наклон (SD/год)"] - t["поведенчески"] - t["съставов"]
    t["|взаимодействие| / |общ наклон|"] = t["взаимодействие"].abs() / t["общ наклон (SD/год)"].abs()
    total = t[["поведенчески", "съставов", "взаимодействие"]].abs().sum(axis=1)
    for c, name in (("поведенчески", "поведение"), ("съставов", "състав"), ("взаимодействие", "взаимодействие")):
        t[f"дял на {name} (от трите)"] = t[c].abs() / total
    t["съставът сам обръща посоката"] = (np.sign(t["поведенчески"] + t["съставов"]) != np.sign(t["поведенчески"])) \
        & (t["поведенчески"].abs() > 1e-6)
    t["обръщането идва от взаимодействието"] = t["съставът обръща посоката"] & ~t["съставът сам обръща посоката"]
    k = ["платформа", "конструкт"]
    return t.merge(sig[k + ["значимо след BH: AR(1) грешки"]], on=k, how="left")


def facebook_routes_check(series: pd.DataFrame, inter: pd.DataFrame) -> pd.DataFrame:
    """Facebook по двата пътя: изнесените таблици и агрегатите от Meta Content Library (само за проверките).

    Публикациите са едни и същи, но конструктите в агрегатите са сметнати и стандартизирани в
    изследователската среда. Сравняват се месечните редове (корелация) и знаците на наклоните;
    мащабът на наклоните не се сравнява, защото стандартизацията е различна.
    """
    a, b = series[series["платформа"] == "facebook"], series[series["платформа"] == EXTERNAL]
    ia, ib = inter[inter["платформа"] == "facebook"].set_index("конструкт"), inter[inter["платформа"] == EXTERNAL].set_index("конструкт")
    rows = []
    for c in sorted(set(b["конструкт"]) & set(a["конструкт"])):
        x, y = a[a["конструкт"] == c].set_index("месец"), b[b["конструкт"] == c].set_index("месец")
        m = x.index.intersection(y.index)
        if len(m) < 6 or c not in ia.index or c not in ib.index:
            continue
        row = {"конструкт": c, "общи месеци": len(m)}
        for col in ("обща средна", "при постоянни дялове", "при постоянни равнища"):
            row[f"r: {col}"] = float(np.corrcoef(x.loc[m, col], y.loc[m, col])[0, 1])
        for k, col in (("общ наклон", "общ наклон (SD/год)"), ("поведенчески", "поведенчески"), ("съставов", "съставов")):
            row[f"{k}: изнесени таблици"], row[f"{k}: Content Library"] = float(ia.loc[c, col]), float(ib.loc[c, col])
            row[f"еднакъв знак: {k}"] = bool(np.sign(ia.loc[c, col]) == np.sign(ib.loc[c, col]))
        row["обръща посоката: изнесени таблици"] = bool(ia.loc[c, "съставът обръща посоката"])
        row["обръща посоката: Content Library"] = bool(ib.loc[c, "съставът обръща посоката"])
        rows.append(row)
    return pd.DataFrame(rows)


def trend_decompose(platform: str, counts: pd.DataFrame, levels_by_construct: dict[str, pd.DataFrame],
                    min_rows: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Трендът на общата средна, на реда при постоянни дялове и на реда при постоянни равнища.

    counts: месеци × медии (брой публикации). Връща таблицата с наклоните,
    самите редове (дълъг вид) и промяната в дяловете.
    """
    weights = counts.div(counts.sum(axis=1), axis=0)
    rows, series = [], []
    for construct, levels in levels_by_construct.items():
        levels = levels.reindex(index=counts.index, columns=counts.columns)
        levels = levels.mask(counts < min_rows)
        levels = levels.fillna(levels.mean())
        if levels.isna().all().all():
            continue
        mean_w, mean_x = weights.mean(), levels.mean()
        total = (weights * levels).sum(axis=1)
        behaviour = (levels * mean_w).sum(axis=1)
        composition = (weights * mean_x).sum(axis=1)
        st, sb, sc = _slope(total.to_numpy()), _slope(behaviour.to_numpy()), _slope(composition.to_numpy())
        magnitude = abs(sb["наклон"]) + abs(sc["наклон"])
        share = abs(sc["наклон"]) / magnitude if magnitude > 0 else np.nan
        flipped = bool(np.isfinite(st["наклон"]) and np.isfinite(sb["наклон"])
                       and np.sign(st["наклон"]) != np.sign(sb["наклон"]) and abs(sb["наклон"]) > 1e-6)
        rows.append({"платформа": platform, "конструкт": construct, "месеци": int(np.isfinite(total).sum()),
                     "общ наклон (SD/год)": st["наклон"], "Sig. (общ)": st["p"], "Durbin-Watson (общ)": st["dw"],
                     "поведенчески": sb["наклон"], "Sig. (поведенчески)": sb["p"],
                     "съставов": sc["наклон"], "Sig. (съставов)": sc["p"],
                     "дял на състава": share, "съставът обръща посоката": flipped})
        series.append(pd.DataFrame({"платформа": platform, "конструкт": construct, "месец": total.index,
                                    "обща средна": total.to_numpy(), "при постоянни дялове": behaviour.to_numpy(),
                                    "при постоянни равнища": composition.to_numpy()}))
    w = weights * 100
    edge = min(6, max(1, len(w) // 6))
    shares = pd.DataFrame({"платформа": platform, "медия": w.columns,
                           "дял в началото, %": w.iloc[:edge].mean().to_numpy(),
                           "дял в края, %": w.iloc[-edge:].mean().to_numpy()})
    shares["промяна, пр. пункта"] = shares["дял в края, %"] - shares["дял в началото, %"]
    return (pd.DataFrame(rows), pd.concat(series, ignore_index=True) if series else pd.DataFrame(),
            shares.sort_values("промяна, пр. пункта", ascending=False))


def index_decompose(platform: str, counts: pd.DataFrame, levels_by_construct: dict[str, pd.DataFrame],
              min_rows: int, period: int = PERIOD) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Индексното разлагане за една платформа (само за проверките). counts: месеци × медии (брой публикации)."""
    from .. import checks_stats
    months = len(counts)
    k = min(period, months // 2)
    years = (months - k) / 12.0               # разстояние между средите на двата периода
    base, cur = counts.iloc[:k], counts.iloc[-k:]
    n0, n1 = base.sum(), cur.sum()
    d0, d1 = n0 / n0.sum(), n1 / n1.sum()
    rows = []
    for construct, levels in levels_by_construct.items():
        levels = levels.reindex(index=counts.index, columns=counts.columns)
        levels = levels.mask(counts < min_rows)
        levels = levels.fillna(levels.mean())
        if levels.isna().all().all():
            continue
        outlet_mean = levels.mean()
        l0, l1 = levels.iloc[:k], levels.iloc[-k:]
        x0 = ((l0 * base).sum() / n0.where(n0 > 0)).fillna(outlet_mean)
        x1 = ((l1 * cur).sum() / n1.where(n1 > 0)).fillna(outlet_mean)
        ok = x0.notna() & x1.notna()
        dec = checks_stats.index_decomposition(x0[ok], d0[ok], x1[ok], d1[ok])
        magnitude = abs(dec["постоянен състав"]) + abs(dec["структурни промени"])
        share = abs(dec["структурни промени"]) / magnitude if magnitude > 0 else np.nan
        flipped = bool(np.sign(dec["общо"]) != np.sign(dec["постоянен състав"]) and abs(dec["постоянен състав"]) > 1e-6)
        rows.append({
            "платформа": platform, "конструкт": construct,
            "средна, базисен период": dec["средна базисен"], "средна, текущ период": dec["средна текущ"],
            "изменение при променлив състав (SD)": dec["общо"],
            "при постоянен състав (SD)": dec["постоянен състав"],
            "от структурните промени (SD)": dec["структурни промени"],
            "общо за година (SD/год)": dec["общо"] / years,
            "постоянен състав за година": dec["постоянен състав"] / years,
            "структурни промени за година": dec["структурни промени"] / years,
            "дял на структурните промени": share,
            "съставът обръща посоката": flipped,
        })
    shares = pd.DataFrame({"платформа": platform, "медия": counts.columns,
                           "дял, базисен период %": (d0 * 100).to_numpy(),
                           "дял, текущ период %": (d1 * 100).to_numpy()})
    shares["промяна, пр. пункта"] = shares["дял, текущ период %"] - shares["дял, базисен период %"]
    # описателната величина на вариант 1: дял в първите и в последните месеци (до 6)
    w = counts.div(counts.sum(axis=1), axis=0) * 100
    edge = min(6, max(1, months // 6))
    shares["промяна по дефиницията на вариант 1, пр. пункта"] = (
        w.iloc[-edge:].mean().to_numpy() - w.iloc[:edge].mean().to_numpy())
    periods = pd.DataFrame({"платформа": [platform], "месеци": [months], "базисен период": [f"{counts.index[0]} – {counts.index[k-1]}"],
                            "текущ период": [f"{counts.index[-k]} – {counts.index[-1]}"], "медии": [counts.shape[1]]})
    return pd.DataFrame(rows), shares.sort_values("промяна, пр. пункта", ascending=False), periods


@register
class Composition(Experiment):
    id = "S9"
    title = "Състав или поведение: проверка на агрегираните трендове"
    question = ("Отразяват ли общите тенденции промяна в начина на писане, или само разместване "
                "на дяловете между медиите?")
    method = ("Моделиране на линеен тренд върху общата месечна средна и върху двата ѝ реда: при постоянни "
              "дялове и при постоянни равнища; Benjamini-Hochberg")
    v1_method = "Разлагане по смяна на дяловете чрез наклони на насрещни месечни серии (Newey-West)"
    v1_module = "attentionlab/experiments/s09_composition.py"

    def run(self, data, **params) -> Result:
        res = Result()
        alpha = data.cfg.alpha
        cells = monthly_cells(data)
        scale = (data.sample / 4_105_279) if data.sample else 1.0
        min_rows = MIN_ROWS if not data.sample else max(2, int(round(MIN_ROWS * scale)))
        parts, series_parts, share_parts, skipped = [], [], [], []
        inputs = []   # (платформа, брой, равнища, праг) – входът на разлагането; ползва се и от проверките
        for platform in ("web", "facebook", "youtube"):
            sub = cells[cells["platform"] == platform]
            if sub["n"].sum() < 500 * scale:
                continue
            constructs = [c for c in construct_names(cells) if sub[f"{c}|брой"].sum() > 0]
            months_ok = sub[sub["n"] >= min_rows].groupby("медия").size()
            keep = months_ok[months_ok >= MIN_MONTHS].index
            if len(keep) < 2:
                skipped.append(f"{platform}: само {len(keep)} медии с достатъчно история")
                continue
            sub = sub[sub["медия"].isin(keep)]
            means = cell_means(sub, constructs)
            counts = means.pivot(index="месец", columns="медия", values="n").fillna(0.0).sort_index()
            levels = {c: means.pivot(index="месец", columns="медия", values=c) for c in constructs}
            inputs.append((platform, counts, levels, min_rows))

        # агрегатите от Meta Content Library (готови средни по страница и месец)
        try:
            ext = pd.read_csv(data.path("f1_dynamics"), encoding="utf-8-sig")
            if {"страница", "месец", "n"} <= set(ext.columns):
                counts = ext.pivot(index="месец", columns="страница", values="n").fillna(0.0).sort_index()
                cons = [c for c in ext.columns if c not in ("страница", "месец", "n") and ext[c].notna().any()]
                levels = {EXTERNAL_NAMES.get(c, c): ext.pivot(index="месец", columns="страница", values=c) for c in cons}
                inputs.append((EXTERNAL, counts, levels, MIN_ROWS))
        except (KeyError, FileNotFoundError) as e:
            skipped.append(f"{EXTERNAL}: няма таблица ({e})")

        for platform, counts, levels, mr in inputs:
            d, s, sh = trend_decompose(platform, counts, levels, mr)
            parts.append(d); series_parts.append(s); share_parts.append(sh)

        dec = pd.concat(parts, ignore_index=True)
        bh = stats.benjamini_hochberg(dec["Sig. (общ)"], alpha)
        dec["Sig. (общ, BH)"], dec["общият тренд е значим"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
        shares = pd.concat(share_parts, ignore_index=True)
        series = pd.concat(series_parts, ignore_index=True)
        res.table("Разлагане на тренда", dec)
        res.table("Промяна в дяловете", shares)
        flipped = dec[dec["съставът обръща посоката"]]
        dominated = dec[dec["дял на състава"] > 0.5]
        res.metric("платформи", float(len(parts)))
        res.metric("проверени двойки", float(len(dec)))
        res.metric("конструкти с обърната посока", float(len(flipped)))
        res.metric("конструкти с преобладаващ състав", float(len(dominated)))
        res.metric("най-голямо разместване (пр. пункта)", float(shares["промяна, пр. пункта"].abs().max()))
        res.metric("значими общи трендове", float(dec["общият тренд е значим"].sum()))
        res.metric("обърната посока при незначим общ тренд", float((~flipped["общият тренд е значим"]).sum()))
        res.dataset = series

        if data.checks:
            # ---- проверка след пилота: значимост на общия тренд при различни грешки ----
            sig = significance_check(series, dec, alpha)
            res.check_table("Значимост на общия тренд при различни грешки", sig)
            nw_key = f"Newey-West, {NW_LAGS_V1} лага"
            for key, label in (("класически", "класически грешки"),
                               (nw_key, f"Newey-West, {NW_LAGS_V1} лага (както във вариант 1)"),
                               ("Newey-West, обичайно правило", "Newey-West, обичаен брой лагове"),
                               ("AR(1) грешки", "AR(1) грешки")):
                res.check_metric(f"значими общи трендове: {label}", float(sig[f"значимо след BH: {key}"].sum()))
            res.check_metric(f"двойки с различна значимост: класически срещу Newey-West, {NW_LAGS_V1} лага",
                             float((sig["значимо след BH: класически"] != sig[f"значимо след BH: {nw_key}"]).sum()))
            res.check_metric(f"двойки с по-малка грешка при Newey-West, {NW_LAGS_V1} лага, отколкото при класическата",
                             float((sig[f"грешка Newey-West {NW_LAGS_V1} / класическа"] < 1).sum()))
            fl = sig[sig["съставът обръща посоката"]]
            res.check_metric("обърната посока при незначим общ тренд (AR(1) грешки)",
                             float((~fl["значимо след BH: AR(1) грешки"]).sum()))
            # ---- проверка след пилота: третата част на разлагането (взаимодействие) ----
            inter = interaction_check(dec, sig)
            res.check_table("Разлагане с взаимодействие", inter)
            fl = inter[inter["съставът обръща посоката"]]
            res.check_metric("обърнати двойки, при които съставът сам обръща посоката",
                             float(fl["съставът сам обръща посоката"].sum()))
            res.check_metric("обърнати двойки, при които обръщането идва от взаимодействието",
                             float((~fl["съставът сам обръща посоката"]).sum()))
            res.check_metric("двойки с взаимодействие над половината от общия наклон",
                             float((inter["|взаимодействие| / |общ наклон|"] > 0.5).sum()))
            res.check_metric("медиана на |взаимодействие| / |общ наклон|",
                             float(inter["|взаимодействие| / |общ наклон|"].median()))
            parts3 = inter[["дял на поведение (от трите)", "дял на състав (от трите)", "дял на взаимодействие (от трите)"]]
            largest = parts3.idxmax(axis=1).str.replace("дял на ", "").str.replace(" (от трите)", "")
            dom = inter["дял на състава"] > 0.5
            res.check_metric("преобладаващ състав (дефиницията на вариант 1)", float(dom.sum()))
            res.check_metric("преобладаващ състав: съставът е най-голямата от трите части", float((dom & (largest == "състав")).sum()))
            res.check_metric("преобладаващ състав: взаимодействието е най-голямата от трите части",
                             float((dom & (largest == "взаимодействие")).sum()))
            # ---- проверка след пилота: двата пътя за Facebook ----
            routes = facebook_routes_check(series, inter)
            if len(routes):
                res.check_table("Facebook: двата пътя на данните", routes)
                res.check_metric("Facebook, двата пътя: конструкти", float(len(routes)))
                for k in ("общ наклон", "поведенчески", "съставов"):
                    res.check_metric(f"Facebook, двата пътя: еднакъв знак ({k})", float(routes[f"еднакъв знак: {k}"].sum()))
                res.check_metric("Facebook, двата пътя: конструкти с r на общия ред под 0,9",
                                 float((routes["r: обща средна"] < 0.9).sum()))
            ip, ish, iper = [], [], []
            for platform, counts, levels, mr in inputs:
                d, s, p = index_decompose(platform, counts, levels, mr)
                ip.append(d); ish.append(s); iper.append(p)
            idx = pd.concat(ip, ignore_index=True)
            res.check_table("Индексно разлагане", idx)
            res.check_table("Периоди на сравнение", pd.concat(iper, ignore_index=True))
            res.check_table("Промяна в дяловете между двата периода", pd.concat(ish, ignore_index=True))
            res.check_metric("индексен метод: конструкти с обърната посока", float(idx["съставът обръща посоката"].sum()))
            res.check_metric("индексен метод: конструкти с преобладаващ състав",
                             float((idx["дял на структурните промени"] > 0.5).sum()))
            # ---- проверка след пилота: устойчивост на етикета при друга дължина на периодите ----
            long = []
            for months in SENSITIVITY_PERIODS:
                for platform, counts, levels, mr in inputs:
                    d, _, _ = index_decompose(platform, counts, levels, mr, period=months)
                    d.insert(0, "период (мес.)", min(months, len(counts) // 2))
                    d.insert(0, "поискан период (мес.)", months)
                    long.append(d)
            long = pd.concat(long, ignore_index=True)
            g = long.groupby(["платформа", "конструкт"], sort=False)
            sens = g["съставът обръща посоката"].agg(lambda s: int(s.sum())).rename("обръща при (брой периоди)").to_frame()
            sens["проверени периоди"] = g.size()
            wide = long.pivot_table(index=["платформа", "конструкт"], columns="поискан период (мес.)",
                                    values="съставът обръща посоката", aggfunc="first")
            for months in SENSITIVITY_PERIODS:
                sens[f"обръща при {months} мес."] = wide[months].astype(bool)
            for col, label in (("общо за година (SD/год)", "общо"), ("постоянен състав за година", "постоянен състав"),
                               ("структурни промени за година", "структурни промени")):
                sens[f"{label}: най-малко"] = g[col].min()
                sens[f"{label}: най-много"] = g[col].max()
                sens[f"{label}: знакът е устойчив"] = (g[col].min() * g[col].max()) > 0
            sens["етикетът е устойчив"] = sens["обръща при (брой периоди)"].isin([0, len(SENSITIVITY_PERIODS)])
            sens = sens.reset_index()
            res.check_table("Устойчивост при различна дължина на периодите", sens)
            res.check_table("Разлагане при различна дължина на периодите", long)
            counts_by_period = long.groupby("поискан период (мес.)")["съставът обръща посоката"].sum()
            res.check_metric("двойки със сменящ се етикет при друга дължина на периодите", float((~sens["етикетът е устойчив"]).sum()))
            res.check_metric("двойки с устойчив знак и на двата компонента",
                       float((sens["постоянен състав: знакът е устойчив"] & sens["структурни промени: знакът е устойчив"]).sum()))
            res.check_metric("обърнати двойки при друга дължина на периодите: най-малко", float(counts_by_period.min()))
            res.check_metric("обърнати двойки при друга дължина на периодите: най-много", float(counts_by_period.max()))
            short = [f"{pl} ({len(c)} мес.)" for pl, c, _, _ in inputs if len(c) // 2 < max(SENSITIVITY_PERIODS)]
            if short:
                res.check_note("Проверката с други периоди: периодът не може да е по-дълъг от половината ред, затова при "
                         + ", ".join(short) + " по-дългите периоди съвпадат (колона „период (мес.)“).")

        if len(flipped):
            res.note("Съставът обръща посоката при: "
                     + ", ".join(f"{r['конструкт']} ({r['платформа']})" for _, r in flipped.iterrows()) + ".")
            weak = flipped[~flipped["общият тренд е значим"]]
            if len(weak):
                res.note(f"При {len(weak)} от тези {len(flipped)} двойки общият тренд не е значимо различен от нула. "
                         "Там етикетът „обръща посоката“ зависи от знака на число, близко до нула; устойчивото "
                         "твърдение е, че поведението и съставът действат в противоположни посоки.")
        for m in skipped:
            res.note("Пропусната платформа – " + m)
        res.note("Разлагането е описателно: показва каква част от движението на общата крива идва от "
                 "разместване на дяловете, а не защо дяловете се разместват. Наклоните на двата реда се "
                 "събират до общия наклон с точност до взаимодействието между дялове и равнища.")
        res.note("Durbin-Watson далеч под 2 означава положителна автокорелация: класическата "
                 "p-стойност тогава е занижена и значимостта се чете предпазливо.")
        return res
