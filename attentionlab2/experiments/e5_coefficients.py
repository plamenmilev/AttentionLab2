"""E5 – Интерпретируеми коефициенти: регресия върху отклоненията от груповите средни.

Извадка и дефиниции: `e06_fixed_effects.py` на вариант 1.
  * наблюдения: публикациите с непразна цел; оператор = медия @ платформа;
    клетка = оператор × месец; клетки с под 30 публикации отпадат;
  * признаци: всички годни признаци; липсващите се запълват с медианата;
    признаците се стандартизират; линейно зависимите отпадат (QR с пивотиране),
    след тях и тези с VIF над 10 – същият подбор като във вариант 1;
  * три стъпала: обединена регресия; отклонения от средната на оператора;
    отклонения от средната на клетката оператор × месец;
  * подбор: 15-те признака с най-голям |β| в третото стъпало (без контролите за формата);
    „устойчив“ = не сменя знака и се променя с под половината от обединената си стойност.
Метод: множествена линейна регресия върху отклоненията от груповите средни
(същите коефициенти като при фиктивни променливи за групите). Стандартните
грешки са класически, със степени на свобода, намалени с броя на групите. Във
вариант 1 грешките са клъстерирани по оператор. Втората таблица проверява
значимостта честно: коефициентът се оценява поотделно за всеки оператор и
стойностите се тестват срещу нула с Wilcoxon signed ranks.

Проверка, добавена след пилота (22.11.2026; не е избрана предварително): дали
разликата в значимостта спрямо вариант 1 идва от малкия брой клъстери. За 15-те
водещи признака в третото стъпало p-стойността се смята (а) с клъстерирани по
оператор грешки и нормално разпределение, както във вариант 1; (б) със същите
грешки и t с G − 1 степени на свобода; (в) с wild cluster bootstrap с
ограничение (тегла на Webb, 9 999 повторения), който е надежден и при малко
клъстери; за (в) се дава и корекция на Benjamini-Hochberg върху 15-те. Основните
таблици и метрики не са променени.

Още една проверка (22.11.2026; не е избрана предварително): два признака участват
в точни тъждества (t_lix = t_avg_sent_len + 100·t_long_word_share; t_valence =
t_positive − t_negative) и кой от тях отпада, решава QR с пивотиране, не
съдържанието. Моделът се оценява при всеки допустим избор (по един отпаднал
признак от всяко тъждество) и се сравняват водещите 15 и устойчивостта им.

Добавка от 24.11.2026 (раздел 18 на „методи и решения“): стълбицата от трите
спецификации за всички признаци в модела, а не само за водещите 15, за да може
знакът на всеки признак да се проследи през стъпалата. Същите три регресии; нова
оценка няма.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import qr

from .. import stats
from ..base import Experiment, Result, register
from ..features import TARGET, feature_columns
from .common import attention_frame, cuts, month_of

MIN_CELL, TOP, MAX_VIF = 30, 15, 10.0
WILD_REPS = 9_999
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
TOLERANCE = 1e-10     # само срещу точна линейна зависимост; при истинските данни не изключва нищо


def independent_columns(matrix: pd.DataFrame, tolerance: float = 1e-8):
    """Максимално подмножество линейно независими колони (QR с пивотиране), както във вариант 1."""
    _, r, pivot = qr(matrix.to_numpy(dtype=float), mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    rank = int((diag > tolerance * diag[0]).sum()) if diag.size else 0
    kept = [matrix.columns[i] for i in sorted(pivot[:rank])]
    return matrix[kept], [c for c in matrix.columns if c not in set(kept)]


IDENTITIES = [("t_lix", "t_avg_sent_len", "t_long_word_share"),   # t_lix = t_avg_sent_len + 100 · t_long_word_share
              ("t_valence", "t_positive", "t_negative")]           # t_valence = t_positive − t_negative


def dropped_choice_check(standardized: pd.DataFrame, dependent: list[str], y: pd.Series, work: pd.DataFrame,
                         chosen: list[str]) -> pd.DataFrame:
    """Водещите 15 признака при всеки допустим избор на отпадналия признак от точните тъждества (само за проверките).

    От всяко тъждество отпада по един признак; останалите отпаднали в основния модел признаци
    (ако има) отпадат и тук. Следват същият подбор по VIF, трите стъпала и подборът на водещите 15.
    """
    import itertools
    groups = [g for g in IDENTITIES if set(g) <= set(standardized.columns)]
    rest = [c for c in dependent if not any(c in g for g in groups)]
    rows = []
    for combo in itertools.product(*groups):
        m = standardized.drop(columns=list(combo) + rest)
        m, _ = prune_vif(m, MAX_VIF)
        fits = {}
        for spec, group in [("обединена", None), ("+ оператор", "оператор"), ("+ оператор×месец", "клетка")]:
            if group is None:
                fits[spec], _ = stats.regression_enter(m, y, tolerance=TOLERANCE)
            else:
                keys = work[group].to_numpy()
                fits[spec], _ = stats.regression_enter(m - m.groupby(keys).transform("mean"),
                                                       y - y.groupby(keys).transform("mean"), tolerance=TOLERANCE,
                                                       df_absorbed=int(work[group].nunique()) - 1)
        strict = pd.Series(fits["+ оператор×месец"].b, index=fits["+ оператор×месец"].names)
        pooled = pd.Series(fits["обединена"].b, index=fits["обединена"].names)
        cand = strict[[not c.startswith("f_format_") for c in strict.index]]
        top = list(cand.abs().sort_values(ascending=False).index[:TOP])
        first, last = pooled.reindex(top), strict.reindex(top)
        flips = (np.sign(first) != np.sign(last)) & (last.abs() > 1e-6)
        stable = (~flips) & ((last - first).abs() < first.abs() * 0.5)
        new, gone = [c for c in top if c not in chosen], [c for c in chosen if c not in top]
        rows.append({"отпадат": ", ".join(combo), "както в основния модел": set(combo) == set(dependent) - set(rest),
                     "R² в рамките": fits["+ оператор×месец"].r2, "устойчиви коефициенти": int(stable.sum()),
                     "сменящи знак": int(flips.sum()), "сменени признака": len(new),
                     "влизат": "; ".join(f"{c} ({strict[c]:+.4f})" for c in new),
                     "излизат": "; ".join(gone), "водещи 15": ", ".join(top)})
    return pd.DataFrame(rows)


def prune_vif(matrix: pd.DataFrame, threshold: float):
    cols, removed = list(matrix.columns), []
    while len(cols) > 2:
        vif = pd.Series(np.diag(np.linalg.inv(np.corrcoef(matrix[cols].to_numpy(float), rowvar=False))), index=cols)
        worst = vif.idxmax()
        if vif[worst] <= threshold:
            break
        cols.remove(worst)
        removed.append(worst)
    return matrix[cols], removed


def wild_cluster_p(Xd: np.ndarray, yd: np.ndarray, gid: np.ndarray, j: int, W: np.ndarray) -> float:
    """Wild cluster bootstrap с ограничение β_j = 0 (WCR), точно по Frisch-Waugh-Lovell.

    Остатъците от модела без признака j се умножават по теглото на клъстера; за всяко
    повторение се пресмята t със същите клъстерирани грешки като за наблюдаваните данни.
    Сумите се правят по клъстери, затова повторенията не минават през наблюденията.
    """
    G = W.shape[1]
    others = np.column_stack([np.ones(len(yd)), np.delete(Xd, j, axis=1)])
    Q, _ = np.linalg.qr(others)
    xt = Xd[:, j] - Q @ (Q.T @ Xd[:, j])
    ut = yd - Q @ (Q.T @ yd)                     # остатъци при нулевата хипотеза
    sxx = xt @ xt
    S = sparse.csr_matrix((np.ones(len(gid)), (gid, np.arange(len(gid)))), shape=(G, len(gid)))
    a = S @ (xt * ut)                            # Σ_g x̃ ũ
    c = S @ (xt * xt)                            # Σ_g x̃²
    R = S @ (xt[:, None] * Q)                    # Σ_g x̃ Q
    P = S @ (Q * ut[:, None])                    # Σ_g Q ũ

    def t_stat(w):
        b = (w @ a) / sxx
        score = w * a - (w @ P) @ R.T - b[:, None] * c
        se = np.sqrt((score ** 2).sum(axis=1) * G / (G - 1)) / sxx
        return b / se
    t0 = t_stat(np.ones((1, G)))[0]
    return float((np.abs(t_stat(W)) >= abs(t0)).mean())


def few_cluster_check(Xd: pd.DataFrame, yd: pd.Series, groups: np.ndarray, chosen: list[str],
                      seed: int, alpha: float) -> pd.DataFrame:
    """Значимост на водещите коефициенти при малко клъстери (проверката след пилота)."""
    import statsmodels.api as sm
    X, y = Xd.to_numpy(float), yd.to_numpy(float)
    cols = list(Xd.columns)
    design = sm.add_constant(X, has_constant="add")
    fit_z = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={"groups": groups})
    fit_t = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    gid, uniq = pd.factorize(groups)
    W = WEBB[np.random.default_rng(seed).integers(0, len(WEBB), size=(WILD_REPS, len(uniq)))]
    idx = [cols.index(c) for c in chosen]
    out = pd.DataFrame({"признак": chosen, "β": fit_z.params[[i + 1 for i in idx]],
                        "Std. Error (клъстерирани)": fit_z.bse[[i + 1 for i in idx]],
                        "Sig. клъстерирани, z (както във вариант 1)": fit_z.pvalues[[i + 1 for i in idx]],
                        "Sig. клъстерирани, t с G − 1 ст. св.": fit_t.pvalues[[i + 1 for i in idx]],
                        "Sig. wild cluster bootstrap": [wild_cluster_p(X, y, gid, i, W) for i in idx]})
    bh = stats.benjamini_hochberg(out["Sig. wild cluster bootstrap"], alpha)
    out["Sig. (BH) wild cluster bootstrap"] = bh["q (BH)"].to_numpy()
    out["значимо: z"] = out["Sig. клъстерирани, z (както във вариант 1)"] < alpha
    out["значимо: t с G − 1"] = out["Sig. клъстерирани, t с G − 1 ст. св."] < alpha
    out["значимо: bootstrap"] = out["Sig. wild cluster bootstrap"] < alpha
    out["значимо: bootstrap (BH)"] = bh["значимо"].to_numpy()
    return out


@register
class Coefficients(Experiment):
    id = "E5"
    title = "Интерпретируеми коефициенти за вниманието"
    question = ("Какъв е приносът на всеки признак към вниманието при контрол за медията и "
                "момента, и устойчив ли е той през спецификациите?")
    method = "Множествена линейна регресия върху отклоненията от груповите средни (оператор; оператор × месец)"
    v1_method = "Регресия с фиксирани ефекти по клетки, клъстерирани грешки по оператор"
    v1_module = "attentionlab/experiments/e06_fixed_effects.py"

    def run(self, data, **params) -> Result:
        res = Result()
        usable_all, _ = feature_columns(data.path("frame"))
        df = attention_frame(data, usable_all, extra=["published_at"])
        df["месец"] = month_of(df["published_at"])
        min_cell = MIN_CELL if not data.sample else max(3, int(MIN_CELL * data.sample / 612_392))
        for label, part in cuts(df):
            suffix = f" · {label}" if label else ""
            work = part.copy()
            features = [c for c in usable_all if work[c].notna().any()]
            # контролите за формата се броят тук, преди отстраняването на зависимите признаци – както във вариант 1
            format_controls = [c for c in features if c.startswith("f_format_")]
            work["оператор"] = work["outlet_name"]
            if work["platform"].nunique() > 1:
                work["оператор"] = work["оператор"] + " @ " + work["platform"]
            work["клетка"] = work["оператор"] + " · " + work["месец"]
            sizes = work.groupby("клетка")["клетка"].transform("size")
            work = work[sizes >= min_cell]

            matrix = work[features].astype(float)
            coverage = matrix.notna().mean()
            matrix = matrix.fillna(matrix.median())
            usable = [c for c in features if matrix[c].std() > 1e-9]
            matrix = (matrix[usable] - matrix[usable].mean()) / matrix[usable].std()
            standardized = matrix
            matrix, dependent = independent_columns(matrix)
            matrix, inflated = prune_vif(matrix, MAX_VIF)
            cols = list(matrix.columns)
            y = work[TARGET].astype(float)

            fits, quality = {}, []
            for spec, group in [("обединена", None), ("+ оператор", "оператор"), ("+ оператор×месец", "клетка")]:
                if group is None:
                    f, out = stats.regression_enter(matrix, y, tolerance=TOLERANCE)
                    absorbed = 0
                else:
                    keys = work[group].to_numpy()
                    yd = y - y.groupby(keys).transform("mean")
                    xd = matrix - matrix.groupby(keys).transform("mean")
                    absorbed = int(work[group].nunique())
                    f, out = stats.regression_enter(xd, yd, tolerance=TOLERANCE, df_absorbed=absorbed - 1)
                if out:
                    res.note(f"{label or 'всички'}, „{spec}“: извън модела поради точна линейна зависимост след "
                             f"центрирането – {', '.join(out)}.")
                fits[spec] = f
                quality.append({"спецификация": spec, "погълнати групи": absorbed, "наблюдения": f.n,
                                "R Square (в рамките)": f.r2, "Adjusted R Square": f.adj_r2,
                                "Std. Error of the Estimate": f.see, "F": f.f, "Sig.": f.f_p})
            strict = fits["+ оператор×месец"]
            coef = strict.coefficients(with_constant=False).rename(columns={"": "признак"})
            is_control = coef["признак"].str.startswith("f_format_")
            chosen = list(coef[~is_control].reindex(coef[~is_control]["B"].abs().sort_values(ascending=False).index)["признак"][:TOP])

            ladder = pd.DataFrame({"признак": chosen})
            for spec, f in fits.items():
                b = pd.Series(f.b, index=f.names)
                ladder[f"β · {spec}"] = b.reindex(chosen).to_numpy()
            ladder["Std. Error"] = coef.set_index("признак").loc[chosen, "Std. Error"].to_numpy()
            ladder["t"] = coef.set_index("признак").loc[chosen, "t"].to_numpy()
            ladder["Sig."] = coef.set_index("признак").loc[chosen, "Sig."].to_numpy()
            first, last = ladder["β · обединена"], ladder["β · + оператор×месец"]
            ladder["промяна спрямо обединената"] = last - first
            ladder["сменя знак"] = (np.sign(first) != np.sign(last)) & (last.abs() > 1e-6)
            ladder["устойчив"] = (~ladder["сменя знак"]) & (ladder["промяна спрямо обединената"].abs() < first.abs() * 0.5)

            # добавка от 24.11.2026 (раздел 18): същата стълбица за всички признаци в модела
            full = pd.DataFrame({"признак": cols})
            for spec, f in fits.items():
                full[f"β · {spec}"] = pd.Series(f.b, index=f.names).reindex(cols).to_numpy()
            by_name = coef.set_index("признак")
            for c in ("Std. Error", "t", "Sig."):
                full[f"{c} (оператор×месец)"] = by_name[c].reindex(cols).to_numpy()
            f0, f2 = full["β · обединена"], full["β · + оператор×месец"]
            full["сменя знак"] = (np.sign(f0) != np.sign(f2)) & (f2.abs() > 1e-6) & f0.notna() & f2.notna()
            full["сред водещите 15"] = full["признак"].isin(chosen)

            # честна значимост: коефициентът по оператор, после тест върху операторите
            per_op = []
            for op, g in work.groupby("оператор", sort=True):
                idx = g.index
                keys = g["клетка"].to_numpy()
                xd = matrix.loc[idx] - matrix.loc[idx].groupby(keys).transform("mean")
                yd = y.loc[idx] - y.loc[idx].groupby(keys).transform("mean")
                if len(g) < 10 * len(cols):
                    continue
                # предикторите без вариация вътре в оператора и тези под прага на толеранса не влизат
                f, _ = stats.regression_enter(xd, yd, df_absorbed=g["клетка"].nunique() - 1)
                if f.k < 2:
                    continue
                per_op.append(pd.Series(f.b, index=f.names, name=op))
            two_step = pd.DataFrame()
            if len(per_op) >= 6:
                B = pd.DataFrame(per_op)
                rows = []
                for c in chosen:
                    v = B[c].dropna().to_numpy() if c in B else np.array([])
                    if v.size < 6:
                        continue
                    w = stats.wilcoxon_signed_ranks(v)
                    t = stats.t_test_one_sample(v)
                    rows.append({"признак": c, "оператори": v.size, "среден β по оператори": float(v.mean()),
                                 "медианен β": float(np.median(v)), "положителни": int((v > 0).sum()),
                                 "отрицателни": int((v < 0).sum()), "Wilcoxon Z": w["Z"],
                                 "Wilcoxon Sig.": w["p_exact"] if np.isfinite(w["p_exact"]) else w["p"],
                                 "r = Z/√n": w["r"], "t": t["t"], "t-тест Sig.": t["p"]})
                two_step = pd.DataFrame(rows)
                if len(two_step):
                    bh = stats.benjamini_hochberg(two_step["Wilcoxon Sig."], data.cfg.alpha)
                    two_step["Sig. (BH)"], two_step["значимо"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()

            if data.checks:
                # проверка след пилота: значимост при малко клъстери
                keys = work["клетка"].to_numpy()
                few = few_cluster_check(matrix[cols] - matrix[cols].groupby(keys).transform("mean"),
                                        y - y.groupby(keys).transform("mean"), work["оператор"].to_numpy(),
                                        chosen, data.cfg.seed, data.cfg.alpha)
                if len(two_step):
                    few["Sig. (BH) тест върху операторите"] = two_step.set_index("признак")["Sig. (BH)"].reindex(chosen).to_numpy()
                res.check_table(f"Значимост при малко клъстери{suffix}", few)
                res.check_metric("значими при клъстерирани грешки, z (както във вариант 1)", float(few["значимо: z"].sum()), label)
                res.check_metric("значими при клъстерирани грешки, t с G − 1 ст. св.", float(few["значимо: t с G − 1"].sum()), label)
                res.check_metric("значими при wild cluster bootstrap", float(few["значимо: bootstrap"].sum()), label)
                res.check_metric("значими при wild cluster bootstrap след BH", float(few["значимо: bootstrap (BH)"].sum()), label)

                # проверка след пилота: кой от линейно зависимите признаци отпада
                alt = dropped_choice_check(standardized, dependent, y, work, chosen)
                if len(alt) > 1:
                    res.check_table(f"Водещи признаци при друг избор на отпадналия признак{suffix}", alt)
                    other = alt[~alt["както в основния модел"]]
                    res.check_metric("друг избор на отпадналия признак: изборите", float(len(other)), label)
                    res.check_metric("друг избор на отпадналия признак: избори, които сменят водещите 15",
                                     float((other["сменени признака"] > 0).sum()), label)
                    res.check_metric("друг избор на отпадналия признак: най-много сменени признака",
                                     float(other["сменени признака"].max()), label)
                    res.check_metric("друг избор на отпадналия признак: устойчиви, най-малко",
                                     float(alt["устойчиви коефициенти"].min()), label)
                    res.check_metric("друг избор на отпадналия признак: устойчиви, най-много",
                                     float(alt["устойчиви коефициенти"].max()), label)

            res.table(f"Стълбица от спецификации{suffix}", ladder)
            res.table(f"Стълбица от спецификации: всички признаци{suffix}", full)
            res.metric("сменящи знак сред всички признаци", float(full["сменя знак"].sum()), label)
            res.table(f"Model Summary по спецификации{suffix}", pd.DataFrame(quality))
            res.table(f"Coefficients (оператор×месец){suffix}", coef)
            res.table(f"ANOVA (оператор×месец){suffix}", strict.anova())
            if len(two_step):
                res.table(f"Коефициенти по оператори: тест върху операторите{suffix}", two_step)
            collin = pd.DataFrame({"признак": strict.names, "Tolerance": strict.tolerance,
                                   "VIF": 1 / strict.tolerance, "състояние": "задържан"})
            collin = pd.concat([collin, pd.DataFrame({"признак": dependent, "състояние": "линейно зависим"}),
                                pd.DataFrame({"признак": inflated, "състояние": f"VIF над {MAX_VIF:.0f}"})], ignore_index=True)
            res.table(f"Колинеарност{suffix}", collin)

            res.metric("наблюдения", float(strict.n), label)
            res.metric("погълнати клетки", float(work["клетка"].nunique()), label)
            res.metric("оператори", float(work["оператор"].nunique()), label)
            res.metric("R² в рамките", strict.r2, label)
            res.metric("устойчиви коефициенти", float(ladder["устойчив"].sum()), label)
            res.metric("сменящи знак", float(ladder["сменя знак"].sum()), label)
            res.metric("контроли за формата", float(len(format_controls)), label)
            res.metric("контроли за формата, останали в модела", float(is_control.sum()), label)
            res.metric("отпаднали линейно зависими", ", ".join(dependent) or "няма", label)
            if len(two_step):
                res.metric("значими при тест върху операторите (от 15)", float(two_step["значимо"].sum()), label)
                res.metric("със същия знак при тест върху операторите",
                           float((np.sign(two_step["среден β по оператори"].to_numpy())
                                  == np.sign(ladder.set_index("признак").loc[two_step["признак"], "β · + оператор×месец"].to_numpy())).sum()), label)
            thin = [f"{c} ({coverage[c]:.0%})" for c in cols if coverage[c] < 0.5]
            if thin:
                res.note(f"{label or 'всички'}: признаци, налични за под половината наблюдения – {', '.join(thin)}. "
                         "Липсващото е запълнено с медианата и коефициентът идва от редовете, където признакът съществува.")
            if not label:
                out = matrix.copy()
                out.insert(0, TARGET, y)
                out.insert(0, "клетка", work["клетка"])
                out.insert(0, "оператор", work["оператор"])
                res.dataset = out
        res.note("Коефициентите са върху стандартизирани признаци: промяна в целта при едно стандартно "
                 "отклонение промяна в признака.")
        res.note("Класическите стандартни грешки приемат независими наблюдения и при стотици хиляди "
                 "публикации обявяват за значим почти всеки коефициент. Затова изводът стъпва на "
                 "устойчивостта през трите стъпала и на теста върху операторите, не на отделната p-стойност.")
        res.note("Четвъртото и петото стъпало на вариант 1 (тема и предметна област) не са част от пилота.")
        if data.sample:
            res.note(f"ПРОБА: прагът за клетка е {min_cell} вместо {MIN_CELL}.")
        return res
