"""S4 – Кросплатформена адаптация на едно и също съдържание.

Извадка и дефиниции: `s04_crossplatform.py` на вариант 1 (пускане S4_20260915-121808).
  * пълният поток на трите платформи за последните три месеца на всяка от тях
    (началото е датата на последната публикация в суровата таблица минус три месеца);
  * само медиите, които присъстват на повече от една платформа;
  * съответствие = същата медия, разлика до ±24 часа и косинусова близост ≥ 0,70
    между ембедингите на двете заглавия; за всяка публикация от лявата платформа се
    взима най-близката от дясната. Ембедингите са тези на вариант 1 и се четат готови
    от кеша му – нови вектори не се пресмятат;
  * 37-те текстови признака се четат готови от `analysis_frame.parquet`;
    конструктите са средна на z-стандартизираните признаци, като стандартизацията е
    върху тримесечния срез (както във вариант 1), не върху целия корпус;
  * пренасяне на профила: целият корпус, уеб и Facebook, медии с поне 200 публикации
    на платформата, само конструктите, съставени от дялове.
Метод: Wilcoxon signed ranks върху сдвоените разлики (B − A) за всяка двойка платформи
и всеки показател, с корекция на Benjamini-Hochberg върху всички тестове наведнъж –
същият метод като във вариант 1. Профилите на медиите в двете платформи се сравняват
с r на Pearson (във вариант 1: Spearman ρ).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .. import stats
from ..base import Experiment, Result, register
from ..features import ALL_TEXT, CONSTRUCT_INDICES
from ..vectors import VectorCache

PLATFORMS = ("web", "facebook", "youtube")
SAMPLE_OUTLETS = 4          # при проба: само медиите с най-малко публикации в среза
PORTABLE_THRESHOLD = 0.4    # прагът на вариант 1 за „профилът се пренася“

# Конструктите, чиито съставки са дялове, а не броеве (вариант 1, COMPARABLE_CONSTRUCTS):
# само те са сравними между заглавие и публикация във Facebook, която е по-дълга.
COMPARABLE_CONSTRUCTS = {
    "негативност": ["t_negative"],
    "положителност": ["t_positive"],
    "емоционална възбуда": ["t_arousal"],
    "въпросна рамка": ["t_has_question", "t_question_word"],
    "подмамване": ["t_deictic", "t_curiosity_lexicon", "t_second_person", "t_imperative", "t_superlative"],
    "забележимост (само дялове)": ["t_upper_share", "t_media_marker", "t_attribution", "t_punct_density"],
    "четимост": ["t_lix", "t_long_word_share", "t_type_token_ratio"],
}


def window_starts(data, months_back: int) -> dict[str, pd.Timestamp]:
    """Начало на среза за всяка платформа, както в `load_window` на вариант 1."""
    out = {}
    for platform in PLATFORMS:
        column = pq.ParquetFile(data.path(platform)).read(columns=["published_at"]).column(0)
        last = pd.Timestamp(pc.max(column).as_py())
        last = last.tz_localize("UTC") if last.tzinfo is None else last.tz_convert("UTC")
        out[platform] = pd.Timestamp(str((last - pd.DateOffset(months=months_back)).date()), tz="UTC")
    return out


def epoch_seconds(series: pd.Series) -> np.ndarray:
    return ((series - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def match_pairs(left: pd.DataFrame, right: pd.DataFrame, left_vectors: np.ndarray, right_vectors: np.ndarray,
                window_hours: float, threshold: float):
    """За всеки ред отляво: най-близкият по смисъл ред отдясно в прозореца, ако близостта стига прага."""
    left_time, right_time = epoch_seconds(left["published_at"]), epoch_seconds(right["published_at"])
    order = np.argsort(right_time)
    right_sorted = right_time[order]
    window = window_hours * 3600.0
    li, ri, sim = [], [], []
    for i, moment in enumerate(left_time):
        start = np.searchsorted(right_sorted, moment - window, side="left")
        end = np.searchsorted(right_sorted, moment + window, side="right")
        if end <= start:
            continue
        candidates = order[start:end]
        sims = right_vectors[candidates] @ left_vectors[i]
        best = int(np.argmax(sims))
        if sims[best] >= threshold:
            li.append(i)
            ri.append(int(candidates[best]))
            sim.append(float(sims[best]))
    return li, ri, sim


def paired_tests(pairs: pd.DataFrame, constructs: list[str], features: list[str], alpha: float) -> pd.DataFrame:
    rows = []
    for pair_name, group in pairs.groupby("двойка", sort=True):
        for level, names in (("конструкт", constructs), ("признак", features)):
            for name in names:
                d = pd.to_numeric(group[f"Δ {name}"], errors="coerce").dropna().to_numpy(float)
                if d.size < 20 or np.allclose(d, 0):
                    continue
                w = stats.wilcoxon_signed_ranks(d)
                rows.append({"двойка": pair_name, "ниво": level, "показател": name, "N": int(d.size),
                             "Negative Ranks": w["n_neg"], "Positive Ranks": w["n_pos"],
                             "Ties": int(d.size - w["n"]),
                             "средна разлика": float(d.mean()), "медианна разлика": float(np.median(d)),
                             "Z": w["Z"], "Asymp. Sig. (2-tailed)": w["p"], "r = Z/√n": w["r"],
                             "дял положителни − дял отрицателни": float(np.mean(d > 0) - np.mean(d < 0))})
    table = pd.DataFrame(rows)
    if len(table):
        bh = stats.benjamini_hochberg(table["Asymp. Sig. (2-tailed)"], alpha)
        table["Sig. (BH)"] = bh["q (BH)"].to_numpy()
        table["значимо"] = bh["значимо"].to_numpy()
    return table


def portability(data, min_items: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """r между профилите на медиите в уеб и във Facebook, по конструкт (целият корпус).

    Връща таблицата по конструкти и профилите по медии. До r стои обхватът му при
    изваждане на по една медия: при четиринайсет единици една крайна медия може да
    определи стойността.
    """
    keys = data.read("frame", ["platform", "outlet_name"], platforms=["web", "facebook"])
    platform, outlet = keys["platform"].astype(str).to_numpy(), keys["outlet_name"].astype(str).to_numpy()
    del keys
    rows, profile_rows = [], []
    for construct, columns in COMPARABLE_CONSTRUCTS.items():
        block = data.read("frame", columns, platforms=["web", "facebook"]).astype(float)
        profiles = {}
        for p in ("web", "facebook"):
            mask = platform == p
            sizes = pd.Series(outlet[mask]).value_counts()
            keep = mask & np.isin(outlet, sizes[sizes >= min_items].index.to_numpy())
            part = block[keep]
            if part.empty:
                break
            z = (part - part.mean()) / part.std().replace(0, np.nan)
            profiles[p] = z.mean(axis=1).groupby(outlet[keep]).mean()
        if len(profiles) < 2:
            continue
        shared = profiles["web"].index.intersection(profiles["facebook"].index)
        if len(shared) < 4:
            continue
        web, fb = profiles["web"][shared], profiles["facebook"][shared]
        c = stats.correlation(web, fb)
        row = {"конструкт": construct, "медии": len(shared), "r (уеб ↔ facebook)": c["r"], "Sig.": c["p"],
               "пренася се": bool(c["r"] > PORTABLE_THRESHOLD)}
        # устойчивост: същото r след изваждане на по една медия (добавено на 23.11.2026, след резултата)
        without = pd.Series({o: stats.correlation(web.drop(o), fb.drop(o))["r"] for o in shared})
        pivot = (without - c["r"]).abs().idxmax()
        row.update({"r без една медия: най-малко": float(without.min()), "r без една медия: най-много": float(without.max()),
                    "медия с най-голямо влияние": pivot, "r без нея": float(without[pivot]),
                    "пренася се при всяко изваждане": bool(without.min() > PORTABLE_THRESHOLD),
                    "не се пренася при нито едно изваждане": bool(without.max() <= PORTABLE_THRESHOLD)})
        for o in shared:
            profile_rows.append({"конструкт": construct, "медия": o, "профил в уеб": float(web[o]),
                                 "профил във Facebook": float(fb[o]), "r без тази медия": float(without[o])})
        if data.checks:
            row["Spearman ρ (само за сравнение с вариант 1)"] = stats.correlation(
                profiles["web"][shared], profiles["facebook"][shared], kind="spearman")["r"]
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(profile_rows)


@register
class CrossPlatform(Experiment):
    id = "S4"
    title = "Кросплатформена адаптация на едно и също съдържание"
    question = ("Как една и съща редакция преопакова едно и също събитие за различните платформи и кои сигнали "
                "се усилват къде?")
    method = ("Wilcoxon signed ranks върху сдвоените разлики, корекция на Benjamini-Hochberg; r на Pearson между "
              "профилите на медиите в уеб и във Facebook")
    v1_method = "Сдвоен тест на Wilcoxon, Benjamini-Hochberg; Spearman ρ между профилите"
    v1_module = "attentionlab/experiments/s04_crossplatform.py"

    def run(self, data, **params) -> Result:
        res = Result()
        cfg = data.cfg
        opt = {**cfg.raw["s4"], **params}
        alpha = cfg.alpha

        # ---- тримесечният срез ----
        starts = window_starts(data, int(opt["months_back"]))
        frame_path = data.path("frame")
        ts_type = ds.dataset(frame_path).schema.field("published_at").type
        lowest = min(starts.values())
        features = [c for c in ALL_TEXT if c in data.columns("frame")]
        frame = data.read("frame", ["item_id", "platform", "outlet_name", "published_at", "title"] + features,
                          flt=ds.field("published_at") >= pa.scalar(lowest.to_pydatetime(), type=ts_type),
                          sample=False)
        frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True)
        for c in ("item_id", "platform", "outlet_name"):
            frame[c] = frame[c].astype(str)
        frame["title"] = frame["title"].astype(object)
        keep = np.zeros(len(frame), dtype=bool)
        for platform, start in starts.items():
            keep |= ((frame["platform"] == platform) & (frame["published_at"] >= start)).to_numpy()
        frame = frame[keep].dropna(subset=["published_at", "title"])
        per_outlet = frame.groupby("outlet_name")["platform"].unique()
        shared = {o: sorted(p) for o, p in per_outlet.items() if len(p) > 1}
        if data.sample:
            sizes = frame[frame["outlet_name"].isin(shared)].groupby("outlet_name").size().sort_values()
            chosen = list(sizes.index[:SAMPLE_OUTLETS])
            shared = {o: shared[o] for o in chosen}
            res.note(f"ПРОБА: съответствия се търсят само за {len(chosen)} медии ({', '.join(chosen)}); "
                     "стандартизацията е върху техния срез.")
        frame = frame[frame["outlet_name"].isin(shared)].reset_index(drop=True)
        frame[features] = frame[features].astype(float)

        scores = pd.DataFrame(index=frame.index)
        for name, columns in CONSTRUCT_INDICES.items():
            present = [c for c in columns if c in features]
            if not present:
                continue
            block = frame[present]
            scores[name] = ((block - block.mean()) / block.std().replace(0, np.nan)).mean(axis=1)
        constructs = list(scores.columns)

        # ---- съответствията ----
        cache = VectorCache(data)
        slices, vectors, capped = {}, {}, []
        missing = [0]            # заглавия без вектор (броят се веднъж за всеки срез)

        def slice_of(outlet, platform):
            key = (outlet, platform)
            if key not in slices:
                part = frame[(frame["outlet_name"] == outlet) & (frame["platform"] == platform)]
                if len(part) > int(opt["max_per_outlet"]):
                    capped.append(f"{outlet} · {platform}")
                    part = part.sample(int(opt["max_per_outlet"]), random_state=42)
                part = part.sort_values("published_at", kind="stable")
                v, miss = cache.text(part["title"].tolist())
                slices[key], vectors[key] = part, np.nan_to_num(v, nan=0.0)
                missing[0] += miss
            return slices[key], vectors[key]

        pairs, coverage = [], []
        for outlet in sorted(shared):
            platforms = shared[outlet]
            for i, lp in enumerate(platforms):
                for rp in platforms[i + 1:]:
                    left, lv = slice_of(outlet, lp)
                    right, rv = slice_of(outlet, rp)
                    li, ri, sim = match_pairs(left, right, lv, rv, float(opt["window_hours"]),
                                              float(opt["similarity_threshold"]))
                    coverage.append({"медия": outlet, "двойка": f"{lp} → {rp}", "публикации A": len(left),
                                     "публикации B": len(right), "намерени двойки": len(li)})
                    if not li:
                        continue
                    lrows, rrows = left.iloc[li], right.iloc[ri]
                    record = pd.DataFrame({"медия": outlet, "двойка": f"{lp} → {rp}", "близост": sim,
                                           "item_id A": lrows["item_id"].to_numpy(),
                                           "item_id B": rrows["item_id"].to_numpy(),
                                           "заглавие A": lrows["title"].to_numpy(),
                                           "заглавие B": rrows["title"].to_numpy()})
                    for c in constructs:
                        record[f"Δ {c}"] = scores.loc[rrows.index, c].to_numpy() - scores.loc[lrows.index, c].to_numpy()
                    for c in features:
                        record[f"Δ {c}"] = rrows[c].to_numpy() - lrows[c].to_numpy()
                    pairs.append(record)
        cache.close()
        missing_total = missing[0]
        coverage = pd.DataFrame(coverage)
        res.table("Намерени съответствия", coverage)
        res.metric("публикации в среза", float(len(frame)))
        res.metric("заглавия без вектор в кеша", float(missing_total))
        if not pairs:
            res.note("Не са намерени съответстващи публикации.")
            return res
        matched = pd.concat(pairs, ignore_index=True)

        # ---- сдвоените тестове ----
        tests = paired_tests(matched, constructs, features, alpha)
        by_construct = tests[tests["ниво"] == "конструкт"].drop(columns="ниво").rename(
            columns={"показател": "конструкт", "средна разлика": "средна разлика (SD)",
                     "медианна разлика": "медианна разлика (SD)"})
        by_feature = tests[tests["ниво"] == "признак"].drop(columns="ниво").rename(
            columns={"показател": "признак", "средна разлика": "средна разлика (в единиците на признака)",
                     "медианна разлика": "медианна разлика (в единиците на признака)"})
        res.table("Разлики по конструкти", by_construct.reset_index(drop=True))
        res.table("Разлики по отделни признаци", by_feature.reset_index(drop=True))
        res.table("Примерни съответствия", matched.nlargest(12, "близост")[
            ["медия", "двойка", "близост", "заглавие A", "заглавие B"]].reset_index(drop=True))
        by_pair = matched.groupby("двойка")["близост"].agg(["count", "mean", "median", "min"]).reset_index()
        by_pair.columns = ["двойка", "N", "средна близост", "медианна близост", "най-малка близост"]
        res.table("Близост по двойка платформи", by_pair)

        res.metric("съответстващи двойки", float(len(matched)))
        res.metric("медии", float(matched["медия"].nunique()))
        res.metric("средна близост", float(matched["близост"].mean()))
        res.metric("тестове", float(len(tests)))
        res.metric("значими разлики", float(tests["значимо"].sum()))
        res.metric("значими разлики при конструктите", float(by_construct["значимо"].sum()))
        for pair_name, n in matched.groupby("двойка").size().items():
            res.metric(f"двойки · {pair_name}", float(n))
        if len(by_construct):
            top = by_construct.loc[by_construct["средна разлика (SD)"].abs().idxmax()]
            res.metric("най-голяма разлика при конструкт (SD)", float(top["средна разлика (SD)"]))
            res.metric("най-голяма разлика: конструкт и двойка", f"{top['конструкт']} · {top['двойка']}")

        # ---- пренася ли се профилът на медията между платформите ----
        port, profiles = portability(data, int(opt["min_items_for_profile"]))
        if len(port):
            port = port.sort_values("r (уеб ↔ facebook)", ascending=False).reset_index(drop=True)
            if data.checks:
                res.check_table("Пренасяне на профила: r и Spearman ρ", port)
                port = port.drop(columns=[c for c in port.columns if c.startswith("Spearman")])
            res.table("Пренасяне на профила между платформите", port)
            res.metric("медии в сравнението на профилите", float(port["медии"].max()))
            res.metric("конструкти с пренасящ се профил", float(port["пренася се"].sum()))
            res.metric("конструкти със значима връзка между профилите", float((port["Sig."] < alpha).sum()))
            for _, r in port.iterrows():
                res.metric(f"r (уеб ↔ facebook) · {r['конструкт']}", float(r["r (уеб ↔ facebook)"]))
                res.metric(f"r без една медия, най-малко · {r['конструкт']}", float(r["r без една медия: най-малко"]))
                res.metric(f"r без една медия, най-много · {r['конструкт']}", float(r["r без една медия: най-много"]))
            res.table("Профили на медиите в уеб и във Facebook", profiles)
            res.metric("конструкти, които се пренасят при всяко изваждане на една медия",
                       float(port["пренася се при всяко изваждане"].sum()))
            res.metric("конструкти, които не се пренасят при нито едно изваждане",
                       float(port["не се пренася при нито едно изваждане"].sum()))
            res.metric("конструкти, при които оценката зависи от една медия",
                       float((~port["пренася се при всяко изваждане"] & ~port["не се пренася при нито едно изваждане"]).sum()))

        res.dataset = matched.drop(columns=["заглавие A", "заглавие B"])[
            ["медия", "двойка", "близост", "item_id A", "item_id B"] + [f"Δ {c}" for c in constructs]]

        first, last = frame["published_at"].min(), frame["published_at"].max()
        res.note(f"Срезът е пълният поток за периода {first:%Y-%m-%d} – {last:%Y-%m-%d} (последните "
                 f"{opt['months_back']} месеца на всяка платформа), {len(frame)} публикации от {len(shared)} медии.")
        res.note(f"Съответствие: същата медия, разлика до ±{opt['window_hours']} ч. и косинусова близост ≥ "
                 f"{float(opt['similarity_threshold']):.2f} между ембедингите на заглавията. Ембедингите са от кеша "
                 "на вариант 1; нови вектори не са пресмятани.")
        if missing_total:
            res.note(f"⚠ За {missing_total} заглавия няма вектор в кеша; те не могат да образуват двойка. Във вариант 1 "
                     "всички заглавия са имали вектор, така че броят на двойките може да се различава.")
        if capped:
            res.note("⚠ Таванът от " + str(opt["max_per_outlet"]) + " публикации на медия и платформа е достигнат при: "
                     + ", ".join(capped) + ". Случайната извадка при тавана не възпроизвежда тази на вариант 1.")
        res.note("Двойките са сдвоени наблюдения: медията и събитието са едни и същи, различава се платформата. "
                 "Разликата е B − A, т.е. дясната платформа минус лявата.")
        res.note("Публикацията във Facebook няма заглавие и е по-дълга от заглавие, а признаците за натоварване и "
                 "броячите в забележимостта растат с дължината. Затова разликите по когнитивно натоварване, по "
                 "дължинните признаци и по забележимост във всяка двойка с Facebook са следствие от измерването, а не "
                 "находка. Сравними са конструктите от дялове; двойката web → youtube е сравнима изцяло.")
        res.note("Величината на ефекта тук е r = Z/√n. Колоната „дял положителни − дял отрицателни“ е числото, което "
                 "вариант 1 нарича „ранг-бисериална r“, и стои за пряко сравнение с неговите таблици.")
        res.note("Профилите на медиите се сравняват с r на Pearson върху броя на медиите, присъстващи и в двете "
                 "платформи; при толкова малко единици отделната стойност е чувствителна. Прагът 0,4 за „пренася се“ "
                 "е този на вариант 1, където е приложен към Spearman ρ. До всяко r стои обхватът му при изваждане на "
                 "по една медия и медията, която го променя най-много; когато обхватът пресича прага, оценката „пренася "
                 "се“ зависи от една медия и това се казва при цитиране.")
        return res
