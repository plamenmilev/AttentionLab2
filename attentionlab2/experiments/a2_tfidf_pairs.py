"""A2 – Свързаните двойки уеб ↔ YouTube: близост по ембединги и по TF-IDF успоредно.

Двойките са тези на вариант 1 (`matched_pairs.parquet`, 48 155): свързването по
ембединги не се повтаря и не се заменя. Тук за същите двойки се пресмята и
косинусова близост по TF-IDF върху лематизираните заглавия и двете мерки се
сравняват: корелация, дял на двойките над предварително избрания праг и какви
са двойките, които TF-IDF не потвърждава.

Проверка, добавена след пилота (22.11.2026; не е избрана предварително): двете
мерки спрямо нулевото разпределение – случайни двойки от заглавията на свързаните
двойки, разбъркани в рамките на медията. Ембедингите на вариант 1 се четат от
кеша му (само за четене). Дава се на кой персентил на случайните двойки е прагът
при всяка мярка, колко неидентични двойки нямат повече общи думи от случайни
(TF-IDF под 99-ия персентил на нулевото) и колко двойки имат различни дати в
двете заглавия. Основните таблици и метрики не са променени.

Добавка от 24.11.2026 (раздел 14 на „методи и решения“): честотното разпределение на
идентичните заглавия по медии (таблицата „свързани двойки по медии“ на вариант 1) –
брой двойки, брой и дял идентични, средна близост по ембединги (пренесена), средна
близост по TF-IDF и медианна разлика във времето между двете публикации. Медиите с
под 1 000 двойки са отбелязани, както в труда.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..text import tfidf_pair_similarity

SMALL_OUTLET = 1000    # под толкова свързани двойки медията не се цитира наравно с останалите (както в труда)


@register
class TfidfPairs(Experiment):
    id = "A2"
    title = "Кросплатформено свързване уеб ↔ YouTube: ембединги и TF-IDF"
    question = "Колко се различават близостта по смисъл (ембединги) и близостта по общи думи (TF-IDF) за едни и същи двойки?"
    method = "TF-IDF с косинусова близост; корелация; Wilcoxon signed ranks за двете мерки; честотни разпределения"
    v1_method = "Близост по ембединги (paraphrase-multilingual-MiniLM-L12-v2) – пренася се без промяна"
    v1_module = "attentionlab/experiments/a2_matching.py; attentionlab/nlp.py"

    def run(self, data, **params) -> Result:
        res = Result()
        cfg = data.cfg.raw["tfidf"]
        thr = float(cfg["confirm_threshold"])
        pairs = load_pairs(data)
        sim, a, b, info = tfidf_pair_similarity(pairs["web_title"].tolist(), pairs["yt_title"].tolist(), cfg)
        pairs["близост TF-IDF"] = sim
        pairs["еднакви леми"] = [x == y for x, y in zip(a, b)]
        valid = pairs.dropna(subset=["близост TF-IDF"])
        diff = valid[~valid["идентично"].astype(bool)]

        # пренесени от вариант 1 (готови колони)
        res.metric("свързани двойки", float(len(pairs)))
        res.metric("дял идентични заглавия", float(pairs["идентично"].mean()))
        res.metric("средна близост", float(pairs["близост"].mean()))
        res.metric("среден jaccard", float(pairs["jaccard"].mean()))
        # новото във вариант 2
        res.metric("средна близост TF-IDF", float(valid["близост TF-IDF"].mean()))
        res.metric("медиана близост TF-IDF", float(valid["близост TF-IDF"].median()))
        c_all = stats.correlation(valid["близост TF-IDF"], valid["близост"])
        c_diff = stats.correlation(diff["близост TF-IDF"], diff["близост"])
        c_jac = stats.correlation(valid["близост TF-IDF"], valid["jaccard"])
        res.metric("r (TF-IDF ↔ ембединги), всички двойки", c_all["r"])
        res.metric("r (TF-IDF ↔ ембединги), неидентични заглавия", c_diff["r"])
        res.metric("r (TF-IDF ↔ jaccard по имена)", c_jac["r"])
        res.metric(f"дял потвърдени от TF-IDF (≥ {thr})", float((valid["близост TF-IDF"] >= thr).mean()))
        res.metric(f"дял потвърдени от TF-IDF (≥ {thr}), неидентични", float((diff["близост TF-IDF"] >= thr).mean()))

        desc = pd.DataFrame({
            "мярка": ["ембединги (вариант 1)", "TF-IDF (вариант 2)", "jaccard по имена (вариант 1)"],
            "N": [pairs["близост"].notna().sum(), valid["близост TF-IDF"].notna().sum(), pairs["jaccard"].notna().sum()],
            "Mean": [pairs["близост"].mean(), valid["близост TF-IDF"].mean(), pairs["jaccard"].mean()],
            "Std. Deviation": [pairs["близост"].std(), valid["близост TF-IDF"].std(), pairs["jaccard"].std()],
            "Minimum": [pairs["близост"].min(), valid["близост TF-IDF"].min(), pairs["jaccard"].min()],
            "Median": [pairs["близост"].median(), valid["близост TF-IDF"].median(), pairs["jaccard"].median()],
            "Maximum": [pairs["близост"].max(), valid["близост TF-IDF"].max(), pairs["jaccard"].max()]})
        res.table("Descriptive Statistics", desc)
        res.table("Correlations", pd.DataFrame([
            {"двойки": "всички", "N": c_all["n"], "r (TF-IDF ↔ ембединги)": c_all["r"], "Sig.": c_all["p"]},
            {"двойки": "неидентични заглавия", "N": c_diff["n"], "r (TF-IDF ↔ ембединги)": c_diff["r"], "Sig.": c_diff["p"]}]))
        w = stats.wilcoxon_signed_ranks(diff["близост"], diff["близост TF-IDF"])
        res.table("Wilcoxon Signed Ranks (TF-IDF − ембединги, неидентични): Ranks", w["Ranks"])
        res.table("Wilcoxon Signed Ranks: Test Statistics", w["Test Statistics"])
        res.metric("Wilcoxon r (TF-IDF − ембединги), неидентични", w["r"])

        sweep = []
        for t in cfg.get("sweep", [thr]):
            sweep.append({"праг": t, "потвърдени, всички %": 100 * float((valid["близост TF-IDF"] >= t).mean()),
                          "потвърдени, неидентични %": 100 * float((diff["близост TF-IDF"] >= t).mean()),
                          "над прага по ембединги, всички %": 100 * float((valid["близост"] >= t).mean())})
        res.table("Дял потвърдени двойки по праг", pd.DataFrame(sweep))

        # ---- по медии (добавка от 24.11.2026): честотно разпределение на идентичните заглавия ----
        by = pairs.groupby("медия", sort=True).agg(
            **{"двойки": ("идентично", "size"), "идентични": ("идентично", "sum"), "дял идентични": ("идентично", "mean"),
               "средна близост (ембединги)": ("близост", "mean"), "средна близост TF-IDF": ("близост TF-IDF", "mean"),
               "среден jaccard": ("jaccard", "mean"), "медианна разлика (ч)": ("разлика_часове", "median")}).reset_index()
        by["идентични"] = by["идентични"].astype(int)
        by[f"под {SMALL_OUTLET} двойки"] = by["двойки"] < SMALL_OUTLET
        by = by.sort_values(["дял идентични", "двойки"], ascending=[False, False]).reset_index(drop=True)
        res.table("Свързани двойки по медии", by)
        res.metric("медии", float(len(by)))
        res.metric(f"медии с под {SMALL_OUTLET} двойки", float(by[f"под {SMALL_OUTLET} двойки"].sum()))
        big = by[~by[f"под {SMALL_OUTLET} двойки"]]
        if len(big):
            res.metric("най-висок дял идентични заглавия по медии", float(big["дял идентични"].max()))
            res.metric("най-висок дял идентични заглавия: медия", str(big.iloc[0]["медия"]))
            res.metric("най-нисък дял идентични заглавия по медии", float(big["дял идентични"].min()))
            res.metric("най-нисък дял идентични заглавия: медия", str(big.iloc[-1]["медия"]))
            res.metric("медии с над половината идентични заглавия", float((big["дял идентични"] > 0.5).sum()))

        bins = [-0.001, 0.2, 0.4, 0.6, 0.8, 0.999999, 1.0]
        labels = ["0–0,2", "0,2–0,4", "0,4–0,6", "0,6–0,8", "0,8–1", "1 (еднакви леми)"]
        freq = pd.cut(valid["близост TF-IDF"].clip(0, 1), bins=bins, labels=labels).value_counts().reindex(labels)
        res.table("Честотно разпределение на близостта по TF-IDF",
                  pd.DataFrame({"интервал": labels, "Frequency": freq.to_numpy(),
                                "Percent": 100 * freq.to_numpy() / len(valid)}))

        missed = valid[valid["близост TF-IDF"] < thr]
        kept = valid[valid["близост TF-IDF"] >= thr]
        res.table("Потвърдени и непотвърдени от TF-IDF двойки", pd.DataFrame({
            "група": [f"TF-IDF ≥ {thr}", f"TF-IDF < {thr}"], "N": [len(kept), len(missed)],
            "средна близост по ембединги": [kept["близост"].mean(), missed["близост"].mean()],
            "среден jaccard": [kept["jaccard"].mean(), missed["jaccard"].mean()],
            "дял идентични заглавия": [kept["идентично"].mean(), missed["идентично"].mean()]}))
        if len(missed) >= 15 and len(kept) >= 15:
            mw = stats.mann_whitney(missed["близост"], kept["близост"], labels=("непотвърдени", "потвърдени"))
            res.metric("δ близост по ембединги (непотвърдени − потвърдени)", mw["delta"])
        examples = missed.sort_values("близост", ascending=False).head(20)
        res.table("Примери: висока близост по ембединги, ниска по TF-IDF",
                  examples[["медия", "web_title", "yt_title", "близост", "близост TF-IDF", "jaccard"]])
        res.table("TF-IDF: параметри", pd.DataFrame({"параметър": list(info) + ["ngram_range", "min_df", "праг"],
                                                      "стойност": list(info.values()) + [str(cfg["ngram_range"]), cfg["min_df"], thr]}))
        res.dataset = pairs[["yt_id", "pub_id", "медия", "идентично", "jaccard", "близост", "близост TF-IDF", "еднакви леми"]]
        if data.sample:
            res.note("Таблицата с двойки е малка: и при проба се използват всички двойки.")
        res.note("Двойките и близостта по ембединги са от вариант 1 и не са преизчислявани. TF-IDF свързва "
                 "текстове по общи думи, ембедингите – по смисъл; по-ниската близост при перифразирани "
                 "заглавия е свойство на метода.")
        res.note(f"Прагът {thr} е избран предварително (същият като при ембедингите в A2 на вариант 1).")

        if data.checks:
            # ---- проверка след пилота: двете мерки спрямо случайни двойки ----
            null_check(res, pairs, cfg, thr, data.path("embeddings"), data.cfg.seed)
        return res


V1_TEXT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"   # вариант 1, config.yaml: text_model
NULL_REPS = 4
QUANTILES = (0.5, 0.9, 0.99, 0.999)
BANDS = [(0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0001)]
DATE = r"(\d{1,2}\.\d{1,2}\.\d{4})"


def _v1_embeddings(path, texts) -> dict:
    """Ембедингите на вариант 1 от кеша му (отваря се само за четене), нормирани до дължина 1."""
    import hashlib
    import sqlite3
    keys = {hashlib.sha256(f"{V1_TEXT_MODEL}\x00{t.strip()}".encode("utf-8")).hexdigest(): t for t in set(texts)}
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    out, ks = {}, list(keys)
    try:
        for s in range(0, len(ks), 500):
            ch = ks[s:s + 500]
            for k, _, blob in con.execute(f"SELECT key, dim, vector FROM embeddings WHERE key IN ({','.join('?' * len(ch))})", ch):
                v = np.frombuffer(blob, dtype=np.float32)
                out[keys[k]] = v / max(float(np.linalg.norm(v)), 1e-9)
    finally:
        con.close()
    return out


def load_pairs(data) -> pd.DataFrame:
    """Свързаните двойки на вариант 1 с текстовите колони като низове (както ги чете A2)."""
    pairs = data.read("matched")
    for c in ("yt_title", "web_title", "yt_id", "pub_id", "медия"):
        pairs[c] = pairs[c].astype(str)
    return pairs


def _shuffled_titles(pairs: pd.DataFrame, kind: str, rng) -> tuple[np.ndarray, np.ndarray]:
    """Случайни двойки заглавия за нулевото разпределение (NULL_REPS разбърквания); еднаквите заглавия отпадат."""
    w, y = [], []
    for _ in range(NULL_REPS):
        if kind == "произволно":
            w += pairs["web_title"].tolist()
            y += pairs["yt_title"].iloc[rng.permutation(len(pairs))].tolist()
        else:
            for _, g in pairs.groupby("медия", sort=True):
                w += g["web_title"].tolist()
                y += g["yt_title"].iloc[rng.permutation(len(g))].tolist()
    w, y = np.array(w, dtype=object), np.array(y, dtype=object)
    keep = w != y
    return w[keep], y[keep]


def tfidf_null_quantile(pairs: pd.DataFrame, cfg: dict, seed: int, q: float = 0.99) -> float:
    """Квантилът на TF-IDF при случайни двойки от същата медия – същото число като в проверката на A2."""
    w, y = _shuffled_titles(pairs, "в същата медия", np.random.default_rng(seed))
    t_null, *_ = tfidf_pair_similarity(list(w), list(y), cfg)
    return float(np.nanquantile(t_null, q))


def date_mismatch(web_titles: pd.Series, yt_titles: pd.Series) -> pd.Series:
    """Двойки, при които и двете заглавия съдържат дата и датите са различни."""
    dw, dy = web_titles.str.extract(DATE)[0], yt_titles.str.extract(DATE)[0]
    norm = lambda s: pd.to_datetime(s, format="%d.%m.%Y", errors="coerce")
    return dw.notna() & dy.notna() & (norm(dw) != norm(dy))


def null_check(res: Result, pairs: pd.DataFrame, cfg: dict, thr: float, emb_path, seed: int) -> None:
    """Близостта по ембединги и по TF-IDF спрямо нулевото разпределение (случайни двойки заглавия; само за проверките).

    Нулевото разпределение: заглавията от свързаните двойки, разбъркани в рамките на медията
    (основното) и изобщо (за сравнение), по NULL_REPS пъти; двойки с еднакви заглавия отпадат.
    """
    V = _v1_embeddings(emb_path, pairs["web_title"].tolist() + pairs["yt_title"].tolist())
    emb = np.array([float(V[a] @ V[b]) if a in V and b in V else np.nan
                    for a, b in zip(pairs["web_title"], pairs["yt_title"])])
    rep = int(np.sum(np.round(emb, 4) == np.round(pairs["близост"].to_numpy(float), 4)))
    rng = np.random.default_rng(seed)
    null_rows, nulls = [], {}
    for kind in ("в същата медия", "произволно"):     # редът е важен: първото разбъркване е това на tfidf_null_quantile
        w, y = _shuffled_titles(pairs, kind, rng)
        t_null, *_ = tfidf_pair_similarity(list(w), list(y), cfg)
        e_null = np.array([float(V[a] @ V[b]) if a in V and b in V else np.nan for a, b in zip(w, y)])
        nulls[kind] = {"ембединги": e_null, "TF-IDF": t_null}
        for measure, v in nulls[kind].items():
            v = v[np.isfinite(v)]
            null_rows.append({"нулево разпределение": kind, "мярка": measure, "двойки": len(v),
                              **{f"квантил {q:g}": float(np.quantile(v, q)) for q in QUANTILES},
                              f"дял ≥ {thr}": float(np.mean(v >= thr)),
                              f"прагът {thr} е персентил": float(np.mean(v < thr)),
                              "дял = 0": float(np.mean(v == 0))})
    nt = pd.DataFrame(null_rows)
    res.check_table("Нулево разпределение на двете мерки", nt)

    t_null = nulls["в същата медия"]["TF-IDF"]
    t99 = float(np.nanquantile(t_null, 0.99))

    # двете мерки на обща скала: персентилът на всяка двойка в нулевото разпределение на своята мярка
    e_sorted = np.sort(nulls["в същата медия"]["ембединги"][np.isfinite(nulls["в същата медия"]["ембединги"])])
    t_sorted = np.sort(t_null[np.isfinite(t_null)])
    pct_e = np.searchsorted(e_sorted, pairs["близост"].to_numpy(float), side="right") / len(e_sorted)
    tf = pairs["близост TF-IDF"].to_numpy(float)
    pct_t = np.where(np.isfinite(tf), np.searchsorted(t_sorted, np.nan_to_num(tf), side="right") / len(t_sorted), np.nan)
    scale_rows = []
    for name, mask in (("всички", np.ones(len(pairs), bool)), ("неидентични", ~pairs["идентично"].astype(bool).to_numpy())):
        ok = mask & np.isfinite(pct_t)
        row = {"двойки": name, "N": int(ok.sum()),
               "медиана на персентила: ембединги": float(np.median(pct_e[ok])),
               "медиана на персентила: TF-IDF": float(np.median(pct_t[ok]))}
        for q in (0.99, 0.999):
            row[f"над {q:g} персентил: ембединги"] = float(np.mean(pct_e[ok] > q))
            row[f"над {q:g} персентил: TF-IDF"] = float(np.mean(pct_t[ok] > q))
        row["по-висок персентил по ембедингите"] = float(np.mean(pct_e[ok] > pct_t[ok]))
        row["по-висок персентил по TF-IDF"] = float(np.mean(pct_e[ok] < pct_t[ok]))
        scale_rows.append(row)
    sc = pd.DataFrame(scale_rows)
    res.check_table("Двете мерки на обща скала", sc)
    ndr = sc[sc["двойки"] == "неидентични"].iloc[0]
    res.check_metric("неидентични над 99-ия персентил на нулевото: ембединги", float(ndr["над 0.99 персентил: ембединги"]))
    res.check_metric("неидентични над 99-ия персентил на нулевото: TF-IDF", float(ndr["над 0.99 персентил: TF-IDF"]))
    res.check_metric("неидентични с по-висок персентил по TF-IDF (дял)", float(ndr["по-висок персентил по TF-IDF"]))
    nd = pairs[~pairs["идентично"].astype(bool)].copy()
    nd = nd[nd["близост TF-IDF"].notna()]
    nd["като случайни"] = nd["близост TF-IDF"] < t99
    band_rows = []
    for lo, hi in BANDS:
        b = nd[(nd["близост"] >= lo) & (nd["близост"] < hi)]
        band_rows.append({"близост по ембединги": f"{lo:g}–{min(hi, 1):g}", "неидентични двойки": len(b),
                          "без повече общи думи от случайни": int(b["като случайни"].sum()),
                          "дял": float(b["като случайни"].mean()) if len(b) else np.nan,
                          "медиана TF-IDF": float(b["близост TF-IDF"].median()) if len(b) else np.nan})
    res.check_table("Двойки без повече общи думи от случайни, по близост по ембединги", pd.DataFrame(band_rows))
    by = nd.groupby("медия", sort=True)["като случайни"].agg(["size", "sum", "mean"]).reset_index()
    by.columns = ["медия", "неидентични двойки", "без повече общи думи от случайни", "дял"]
    res.check_table("Двойки без повече общи думи от случайни, по медии", by.sort_values("дял", ascending=False))

    both = pairs["web_title"].str.extract(DATE)[0].notna() & pairs["yt_title"].str.extract(DATE)[0].notna()
    differ = date_mismatch(pairs["web_title"], pairs["yt_title"])
    dates = pd.DataFrame({"медия": pairs["медия"], "дата в двете заглавия": both, "различни дати": differ,
                          "близост": pairs["близост"]})
    dt = dates.groupby("медия", sort=True).agg(**{"двойки": ("медия", "size"), "дата в двете заглавия": ("дата в двете заглавия", "sum"),
                                                  "различни дати": ("различни дати", "sum")}).reset_index()
    dt["средна близост по ембединги при различни дати"] = [
        float(dates.loc[(dates["медия"] == m) & dates["различни дати"], "близост"].mean()) if n else np.nan
        for m, n in zip(dt["медия"], dt["различни дати"])]
    res.check_table("Двойки с различни дати в двете заглавия", dt[dt["дата в двете заглавия"] > 0])

    same = nt[nt["нулево разпределение"] == "в същата медия"].set_index("мярка")
    res.check_metric("двойки, при които ембедингите на вариант 1 се възпроизвеждат", float(rep))
    res.check_metric(f"прагът {thr} като персентил на нулевото (ембединги)", float(same.loc["ембединги", f"прагът {thr} е персентил"]))
    res.check_metric(f"прагът {thr} като персентил на нулевото (TF-IDF)", float(same.loc["TF-IDF", f"прагът {thr} е персентил"]))
    res.check_metric("99-и персентил на нулевото (TF-IDF)", t99)
    res.check_metric("неидентични двойки без повече общи думи от случайни", float(nd["като случайни"].sum()))
    res.check_metric("неидентични двойки без повече общи думи от случайни (дял)", float(nd["като случайни"].mean()))
    res.check_metric("двойки с различни дати в двете заглавия", float(differ.sum()))
