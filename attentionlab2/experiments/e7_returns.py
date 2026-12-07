"""E7 – Възвръщаемост на обема: конверсия срещу темп на публикуване.

Извадка и дефиниции: `e09_returns.py` на вариант 1.
  * публикациите от Facebook и YouTube с положителен знаменател (`views`: показвания
    във Facebook, гледания в YouTube); конверсия = (реакции + коментари + споделяния +
    харесвания) / views; платформите се гледат поотделно, защото знаменателят не значи едно и също;
  * по медии: брой публикации и медианна конверсия; медии с поне 200 публикации;
  * панел: клетки „оператор × месец“ с поне 30 публикации и положителна медианна конверсия.
Метод (единицата на наблюдение е медията):
  1. между медиите – Curve Estimation, степенен модел (Power): ln(конверсия) върху
     ln(публикации); наклонът е еластичност, r е корелацията между двата логаритъма.
     До него стои r върху суровите стойности;
  1а. стълбица от спецификации в клетките (както в панела на вариант 1): регресия на
     конверсията, на логаритъма ѝ и на ранга ѝ в месеца върху логаритъма на обема –
     обединена, върху отклоненията от средните на оператора, на месеца и на двете заедно;
  2. вътре в медиите – двете величини в клетките се изразяват като отклонения от
     средната за месеца (за да отпадне общото за всички медии), за всяка медия се
     оценява същият наклон, а наклоните се проверяват срещу нула с Wilcoxon signed
     ranks (водещ) и t-тест за една извадка.
Във вариант 1: Spearman ρ между медиите; панелна регресия с фиксирани ефекти по
оператор и месец и клъстерирани грешки.

Добавки от 24.11.2026 (раздел 14 на „методи и решения“) – двете проверки за устойчивост
на вариант 1, оценени със същия степенен модел като водещата връзка:
  * изравнена по формат конверсия – медианите на медията по формат на публикацията,
    претеглени с общия за платформата състав от формати (алгоритъмът на вариант 1), и
    връзката ѝ с обема;
  * независимият път на получаване – медианната конверсия и броят публикации по страници,
    изчислени в средата на Meta (експеримент F1 на вариант 1). Те не могат да се повторят
    и се четат готови от еталона (`data\\еталон\\таблици\\E7`); тук се оценяват само връзката
    между обема и конверсията по този път и съгласието на двата пътя.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from .common import demean_two_way, month_of

MIN_OUTLETS, MIN_POSTS, MIN_POSTS_MONTH, MIN_CELLS, MIN_MONTHS_OUTLET = 5, 200, 30, 60, 6
ENGAGEMENT = ["reactions", "comments", "shares", "likes"]


LADDER_TARGETS = {"конверсия": "конверсия", "log(конверсия)": "ln конверсия", "ранг в месеца": "ранг в месеца"}
LADDER_SPECS = ["обединена", "+ оператор", "+ месец", "+ оператор и месец"]


def power_fit(x, y) -> dict:
    """Степенен модел y = b0·x^b1, оценен като линейна регресия на ln y върху ln x."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    f = stats.regression(pd.DataFrame({"ln x": lx}), ly)
    return {"b1": float(f.b[0]), "se": float(f.se[0]), "t": float(f.t[0]), "p": float(f.p[0]), "r2": f.r2,
            "r": float(np.sign(f.b[0]) * np.sqrt(max(f.r2, 0.0))), "n": f.n, "ln_b0": float(f.intercept), "fit": f}


def format_equalized(part: pd.DataFrame) -> pd.DataFrame:
    """Изравнена по формат конверсия по медии (алгоритъмът на `_конверсия_по_медия` във вариант 1).

    Теглата са дяловете на форматите в цялата платформа; за всяка медия медианите по формат
    се претеглят с тях (върху форматите, които медията има).
    """
    known = part[part["content_format"].notna()]
    weights = known["content_format"].astype(str).value_counts(normalize=True)
    rows = []
    for outlet, block in known.groupby("outlet_name", sort=True):
        by_format = block.groupby(block["content_format"].astype(str))["конверсия"].median()
        w = weights.reindex(by_format.index).fillna(0.0)
        rows.append({"медия": outlet, "формати": int(len(by_format)),
                     "изравнена конверсия": float((by_format * w).sum() / w.sum()) if w.sum() > 0 else np.nan})
    return pd.DataFrame(rows, columns=["медия", "формати", "изравнена конверсия"])


REFERENCE_PATHS = ("таблици", "E7", "конверсия_по_двата_пътя_facebook.csv")   # еталонът на вариант 1 (F1 в средата на Meta)


def independent_path(reference_dir, local: pd.DataFrame) -> pd.DataFrame | None:
    """Конверсията по медии от независимия източник (пренесена) до локалната на вариант 2."""
    path = reference_dir.joinpath(*REFERENCE_PATHS)
    if not path.exists():
        return None
    ref = pd.read_csv(path, encoding="utf-8-sig")
    need = {"медия", "конверсия · F1", "n · F1"}
    if not need <= set(ref.columns):
        return None
    j = local[["медия", "публикации", "конверсия"]].merge(ref[["медия", "конверсия · F1", "n · F1"]], on="медия", how="inner")
    if len(j) < MIN_OUTLETS:
        return None
    out = pd.DataFrame({"медия": j["медия"], "конверсия · локално": j["конверсия"].astype(float),
                        "конверсия · независим източник": j["конверсия · F1"].astype(float),
                        "разлика, %": (j["конверсия · F1"].astype(float) / j["конверсия"].astype(float) - 1) * 100,
                        "n · локално": j["публикации"].astype(int), "n · независим източник": j["n · F1"].astype(int)})
    return out.sort_values("n · локално", ascending=False).reset_index(drop=True)


@register
class VolumeReturns(Experiment):
    id = "E7"
    title = "Възвръщаемост на обема: конверсия срещу темп на публикуване"
    question = "Намалява ли делът ангажираност от достигналите, когато медията публикува повече?"
    method = ("Curve Estimation (степенен модел) между медиите; наклон по медия върху отклоненията от месечната "
              "средна и Wilcoxon signed ranks / t-тест върху наклоните")
    v1_method = "Spearman ρ между медиите; панелна регресия с фиксирани ефекти по оператор и месец, клъстерирани грешки"
    v1_module = "attentionlab/experiments/e09_returns.py"

    def run(self, data, **params) -> Result:
        res = Result()
        scale = (data.sample / 625_302) if data.sample else 1.0
        min_posts = MIN_POSTS if not data.sample else max(10, int(MIN_POSTS * scale))
        min_month = MIN_POSTS_MONTH if not data.sample else max(3, int(MIN_POSTS_MONTH * scale))
        df = data.read("frame", ["platform", "outlet_name", "published_at", "views", "content_format"] + ENGAGEMENT,
                       platforms=["facebook", "youtube"])
        df = df[df["views"].notna() & (df["views"] > 0)].copy()
        df["platform"], df["outlet_name"] = df["platform"].astype(str), df["outlet_name"].astype(str)
        df["конверсия"] = df[ENGAGEMENT].fillna(0).sum(axis=1) / df["views"]
        df["месец"] = month_of(df["published_at"])

        between, per_outlet, slope_rows, tests, structure, cells_all = [], [], [], [], [], []
        ladder, robustness, two_paths, equalized = [], [], None, []
        for platform, part in df.groupby("platform", sort=True):
            # ---- 1. между медиите ----
            tab = part.groupby("outlet_name").agg(публикации=("конверсия", "size"), показвания=("views", "median"),
                                                  конверсия=("конверсия", "median")).reset_index(names="медия")
            tab = tab[(tab["публикации"] >= min_posts) & (tab["конверсия"] > 0)]
            if len(tab) < MIN_OUTLETS:
                continue
            tab.insert(0, "платформа", platform)
            per_outlet.append(tab.sort_values("публикации", ascending=False))
            eq_table = format_equalized(part)
            if len(eq_table):
                equalized.append(eq_table.assign(платформа=platform))
            tab = tab.merge(eq_table, on="медия", how="left")
            pw = power_fit(tab["публикации"], tab["конверсия"])
            raw = stats.correlation(tab["публикации"], tab["конверсия"])
            reach = power_fit(tab["показвания"], tab["конверсия"])
            loo = [power_fit(tab["публикации"].drop(i), tab["конверсия"].drop(i))["r"] for i in tab.index]
            between.append({"платформа": platform, "медии": len(tab), "публикации": int(tab["публикации"].sum()),
                            "константа ln b0 (Power)": pw["ln_b0"],
                            "еластичност b1 (Power)": pw["b1"], "Std. Error": pw["se"], "t": pw["t"], "Sig.": pw["p"],
                            "r (ln обем ↔ ln конверсия)": pw["r"], "R Square": pw["r2"],
                            "r (сурови стойности)": raw["r"], "Sig. (сурови)": raw["p"],
                            "r (ln показвания ↔ ln конверсия)": reach["r"], "Sig. (показвания)": reach["p"],
                            "r след махане на една медия: най-малко": min(loo), "най-много": max(loo)})
            res.metric(f"r обем↔конверсия · {platform}", pw["r"])
            res.metric(f"p · {platform}", pw["p"])
            res.metric(f"еластичност между медиите · {platform}", pw["b1"])
            res.metric(f"r обем↔конверсия (сурови стойности) · {platform}", raw["r"])
            res.metric(f"медии · {platform}", float(len(tab)))

            # ---- 1б. проверки за устойчивост (добавка от 24.11.2026) ----
            check = {"платформа": platform, "медии": len(tab),
                     "r (ln обем ↔ ln конверсия)": pw["r"], "Sig.": pw["p"],
                     "r след махане на една медия: най-малко": min(loo), "най-много": max(loo),
                     "r (ln показвания ↔ ln конверсия)": reach["r"], "Sig. (показвания)": reach["p"]}
            eq = tab[tab["изравнена конверсия"].notna() & (tab["изравнена конверсия"] > 0) & (tab["формати"] >= 1)]
            several = part["content_format"].dropna().astype(str).nunique() >= 2
            if several and len(eq) >= MIN_OUTLETS:
                pe = power_fit(eq["публикации"], eq["изравнена конверсия"])
                re_raw = stats.correlation(eq["публикации"], eq["изравнена конверсия"])
                check.update({"медии с изравнена конверсия": len(eq), "r (ln обем ↔ ln изравнена конверсия)": pe["r"],
                              "Sig. (изравнена)": pe["p"], "еластичност (изравнена)": pe["b1"],
                              "r (сурови стойности, изравнена)": re_raw["r"]})
                res.metric(f"r обем↔изравнена конверсия · {platform}", pe["r"])
                res.metric(f"p (изравнена конверсия) · {platform}", pe["p"])
            res.metric(f"r показвания↔конверсия · {platform}", reach["r"])
            res.metric(f"p (показвания) · {platform}", reach["p"])
            if platform == "facebook":
                two_paths = independent_path(data.cfg.reference_dir, tab)
                if two_paths is not None:
                    pf = power_fit(two_paths["n · независим източник"], two_paths["конверсия · независим източник"])
                    agree = power_fit(two_paths["конверсия · локално"], two_paths["конверсия · независим източник"])
                    worst = two_paths.loc[two_paths["разлика, %"].abs().idxmax()]
                    check.update({"медии по независимия път": len(two_paths),
                                  "r (ln обем ↔ ln конверсия), независим път": pf["r"], "Sig. (независим път)": pf["p"],
                                  "еластичност (независим път)": pf["b1"],
                                  "r между двата пътя (ln конверсия)": agree["r"],
                                  "най-голямо разминаване между пътищата, %": float(worst["разлика, %"]),
                                  "медия с най-голямо разминаване": str(worst["медия"])})
                    res.metric("r обем↔конверсия · facebook по независимия път", pf["r"])
                    res.metric("p · facebook по независимия път", pf["p"])
                    res.metric("r между двата пътя по медии", agree["r"])
                    res.metric("най-голямо разминаване между пътищата, %", float(abs(worst["разлика, %"])))
                    res.metric("медии по независимия път", float(len(two_paths)))
            robustness.append(check)

            # ---- 2. вътре в медиите ----
            cells = part.groupby(["outlet_name", "месец"]).agg(публикации=("конверсия", "size"),
                                                               конверсия=("конверсия", "median")).reset_index()
            below = int((cells["публикации"] < min_month).sum())
            cells = cells[(cells["публикации"] >= min_month) & (cells["конверсия"] > 0)].copy()
            n_out, n_mon = cells["outlet_name"].nunique(), cells["месец"].nunique()
            if n_out < MIN_OUTLETS or len(cells) < MIN_CELLS * (scale if data.sample else 1):
                continue
            cells["ln публикации"], cells["ln конверсия"] = np.log(cells["публикации"].astype(float)), np.log(cells["конверсия"])
            pooled = power_fit(cells["публикации"], cells["конверсия"])
            g = cells.groupby("месец")
            cells["x (отклонение от месеца)"] = cells["ln публикации"] - g["ln публикации"].transform("mean")
            cells["y (отклонение от месеца)"] = cells["ln конверсия"] - g["ln конверсия"].transform("mean")
            slopes = []
            for outlet, c in cells.groupby("outlet_name", sort=True):
                if len(c) < MIN_MONTHS_OUTLET or c["x (отклонение от месеца)"].std() < 1e-9:
                    continue
                f = stats.regression(c[["x (отклонение от месеца)"]], c["y (отклонение от месеца)"])
                slopes.append(float(f.b[0]))
                slope_rows.append({"платформа": platform, "медия": outlet, "месеци": len(c), "еластичност": float(f.b[0]),
                                   "Sig. (на отделния наклон)": float(f.p[0]), "R Square": f.r2})
            slopes = np.array(slopes)
            w, t = stats.wilcoxon_signed_ranks(slopes), stats.t_test_one_sample(slopes)
            wp = w["p_exact"] if np.isfinite(w.get("p_exact", np.nan)) else w["p"]
            tests.append({"платформа": platform, "медии": len(slopes), "еластичност в клетките, обединена": pooled["b1"],
                          "Sig. (обединена)": pooled["p"], "средна еластичност по медии": float(slopes.mean()),
                          "медианна": float(np.median(slopes)), "положителни": int((slopes > 0).sum()),
                          "отрицателни": int((slopes < 0).sum()), "Wilcoxon Z": w["Z"], "Wilcoxon Sig.": wp,
                          "r = Z/√n": w["r"], "t": t["t"], "df": t["df"], "t-тест Sig.": t["p"], "d на Cohen": t["d"]})
            structure.append({"платформа": platform, "оператори": n_out, "месеци": n_mon, "клетки": len(cells),
                              "пълнота": round(len(cells) / max(n_out * n_mon, 1), 3), f"клетки под {min_month}": below,
                              "публикации в панела": int(cells["публикации"].sum())})
            res.metric(f"клетки · {platform}", float(len(cells)))
            res.metric(f"еластичност обединена · {platform}", pooled["b1"])
            res.metric(f"еластичност вътре в оператор · {platform}", float(slopes.mean()))
            res.metric(f"p (вътре в оператор) · {platform}", wp)
            res.metric(f"p (вътре в оператор, t-тест) · {platform}", t["p"])
            # ---- стълбица от спецификации (добавена на 23.11.2026, вж. раздел 12 на „методи и решения“) ----
            cells["ранг в месеца"] = cells.groupby("месец")["конверсия"].rank(pct=True)
            x = cells[["ln публикации"]].rename(columns={"ln публикации": "log(публикации)"})
            for target, column in LADDER_TARGETS.items():
                y = cells[column].astype(float)
                for spec in LADDER_SPECS:
                    if spec == "обединена":
                        yy, xx, absorbed, groups = y, x, 0, 0
                    elif spec == "+ оператор":
                        g = cells["outlet_name"].to_numpy()
                        yy, xx = y - y.groupby(g).transform("mean"), x - x.groupby(g).transform("mean")
                        absorbed, groups = n_out - 1, n_out
                    elif spec == "+ месец":
                        g = cells["месец"].to_numpy()
                        yy, xx = y - y.groupby(g).transform("mean"), x - x.groupby(g).transform("mean")
                        absorbed, groups = n_mon - 1, n_mon
                    else:
                        both, absorbed = demean_two_way(pd.concat([y.rename("__y"), x], axis=1),
                                                        cells["outlet_name"], cells["месец"])
                        yy, xx, groups = both["__y"], both.drop(columns="__y"), n_out + n_mon
                    f = stats.regression(xx, yy.to_numpy(float), df_absorbed=absorbed)
                    ladder.append({"платформа": platform, "целева": target, "спецификация": spec, "погълнати групи": groups,
                                   "клетки": len(cells), "B": float(f.b[0]), "Std. Error": float(f.se[0]),
                                   "t": float(f.t[0]), "Sig.": float(f.p[0]), "R Square (в рамките)": f.r2})
            lad = pd.DataFrame([r for r in ladder if r["платформа"] == platform]).set_index(["целева", "спецификация"])
            for spec, label in (("+ месец", "с месеца"), ("+ оператор", "с оператора"), ("+ оператор и месец", "с оператора и месеца")):
                res.metric(f"еластичност {label} · {platform}", float(lad.loc[("log(конверсия)", spec), "B"]))
                res.metric(f"еластичност {label}: Sig. · {platform}", float(lad.loc[("log(конверсия)", spec), "Sig."]))
            res.metric(f"β конверсия с оператора и месеца · {platform}", float(lad.loc[("конверсия", "+ оператор и месец"), "B"]))
            res.metric(f"β ранг в месеца с оператора и месеца · {platform}", float(lad.loc[("ранг в месеца", "+ оператор и месец"), "B"]))
            res.metric(f"значими при оператор и месец (от трите целеви) · {platform}",
                       float(sum(lad.loc[(t, "+ оператор и месец"), "Sig."] < data.cfg.alpha for t in LADDER_TARGETS)))
            cells.insert(0, "платформа", platform)
            cells_all.append(cells)

        res.metric("платформи", float(len(between)))
        res.table("Между медиите: степенен модел и корелации", pd.DataFrame(between))
        by_outlet = pd.concat(per_outlet, ignore_index=True) if per_outlet else pd.DataFrame()
        if len(by_outlet) and equalized:     # изравнената конверсия се добавя накрая: във видео платформата такава няма
            by_outlet = by_outlet.merge(pd.concat(equalized, ignore_index=True), on=["платформа", "медия"], how="left")
        res.table("Конверсия по медия", by_outlet)
        if robustness:
            res.table("Проверки за устойчивост между медиите", pd.DataFrame(robustness))
        if two_paths is not None:
            res.table("Конверсия по двата пътя (Facebook)", two_paths)
        if tests:
            res.table("Вътре в медиите: тест върху еластичностите", pd.DataFrame(tests))
            res.table("Еластичност по медии", pd.DataFrame(slope_rows))
            res.table("Структура на панела", pd.DataFrame(structure))
            res.table("Панел оператор × месец: стълбица от спецификации", pd.DataFrame(ladder))
            res.dataset = pd.concat(cells_all, ignore_index=True)
        res.note("Единицата на наблюдение е медията: наблюденията между медиите са колкото медиите (14 и 11), "
                 "поради което една точка може да премести корелацията – затова е даден и обхватът след махане на една медия.")
        res.note("Корелацията между медиите тук е r върху логаритмите (степенен модел), а във вариант 1 – Spearman ρ; "
                 "сравняват се посоката и порядъкът. Еластичността в клетките (обединена) е същата величина като във вариант 1.")
        res.note("Вътрешната еластичност е средната на наклоните по медии след изваждане на месечната средна; във "
                 "вариант 1 тя е коефициент от регресия с фиксирани ефекти по оператор и месец.")
        res.note("Изравнената конверсия претегля медианите по формат с общия за платформата състав от формати; във "
                 "видео платформата форматът е един и такава проверка няма.")
        res.note("Конверсията и броят публикации по независимия път са изчислени в средата на Meta във вариант 1 (F1) и "
                 "са пренесени от еталона; тук са оценени само връзката между тях (същият степенен модел) и съгласието "
                 "с локалната конверсия. При проба локалната конверсия е върху извадка и разминаването не се тълкува.")
        if data.sample:
            res.note(f"ПРОБА: праговете са намалени ({min_posts} публикации на медия, {min_month} на клетка).")
        return res
