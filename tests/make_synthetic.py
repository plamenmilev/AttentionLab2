"""Изкуствен „вариант 1“ за проверка на кода без истинските данни.

Създава папка със същата структура и същите колони като входа на AttentionLab2,
но със случайни стойности. Числата нямат съдържателен смисъл; целта е да се
провери, че всички модули се изпълняват.

    python tests/make_synthetic.py <папка>
    set ATTENTIONLAB_V1=<папка>   (Linux: export ATTENTIONLAB_V1=<папка>)
    python -m attentionlab2.snapshot make
    python run_experiments.py --pilot --sample 20000
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from attentionlab2.features import ALL_FEATURES, ALL_IMAGE, FORMAT_FEATURES  # noqa: E402


def main(root: str, n_web=60000, n_fb=24000, n_yt=6000, seed=1):
    rng = np.random.default_rng(seed)
    root = Path(root)
    outlets = [f"Медия {i:02d}" for i in range(14)]
    parts = []
    for platform, n, start in (("web", n_web, "2021-07-01"), ("facebook", n_fb, "2023-07-01"), ("youtube", n_yt, "2024-07-01")):
        span = (pd.Timestamp("2026-06-30") - pd.Timestamp(start)).total_seconds()
        ts = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(rng.uniform(0, span, n), unit="s")
        outs = rng.choice(outlets if platform != "youtube" else outlets[:11], n)
        df = pd.DataFrame({"item_id": [f"{platform}:{i}" for i in range(n)], "platform": platform,
                           "dataset": platform, "outlet_name": outs, "lang": "bg",
                           "published_at": ts, "title": [f"Заглавие {i} за новина" for i in range(n)],
                           "text": "", "url": "", "image_path": None, "duration_s": np.nan,
                           "content_format": None, "views": rng.lognormal(6, 2, n), "age_days": rng.uniform(1, 900, n)})
        for c in ALL_FEATURES:
            if c.startswith("i_"):
                df[c] = rng.normal(0.5, 0.2, n) if platform == "youtube" and c != "i_aspect_ratio" else (1.78 if platform == "youtube" else np.nan)
            elif c in FORMAT_FEATURES:
                df[c] = 0.0
            elif c in ("t_has_question", "t_question_word", "t_has_number", "t_is_weekend", "t_ellipsis"):
                df[c] = (rng.uniform(size=n) < 0.15).astype(float)
            else:
                df[c] = np.abs(rng.normal(1, 0.6, n)).round(2)
        if platform == "facebook":
            fmt = rng.choice(["links", "photos", "videos", "albums"], n, p=[0.6, 0.25, 0.1, 0.05])
            for k in ("links", "photos", "videos", "albums"):
                df[f"f_format_{k}"] = (fmt == k).astype(float)
        df["t_valence"] = df["t_positive"] - df["t_negative"]
        df["t_lix"] = df["t_avg_sent_len"] * 10 + df["t_long_word_share"] * 100
        df["t_curiosity_index"] = (df["t_deictic"] + df["t_ellipsis"]) / 3
        if platform == "web":
            df["y_age_adjusted"] = np.nan
        else:
            signal = 0.2 * df["t_negative"] - 0.1 * df["t_has_question"] + 0.05 * (df["t_lix"] - 60) - 0.002 * (df["t_lix"] - 60) ** 2
            df["y_age_adjusted"] = (signal - signal.mean()) / signal.std() * 0.3 + rng.normal(0, 1, n)
        parts.append(df)
    frame = pd.concat(parts, ignore_index=True)
    for c in ("likes", "comments", "shares", "reactions", "fb_like", "fb_love", "fb_haha", "fb_wow", "fb_sad", "fb_angry",
              "fb_care", "y_engagement_raw", "y_log_engagement", "y_relative", "y_high_attention"):
        frame[c] = np.nan
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (root / "data" / "interim").mkdir(parents=True, exist_ok=True)
    (root / "data" / "cache").mkdir(parents=True, exist_ok=True)
    frame.to_parquet(root / "data" / "processed" / "analysis_frame.parquet", index=False, row_group_size=30000)

    k = 3000
    web_ids = frame.loc[frame["platform"] == "web", "item_id"].sample(k, random_state=1).to_numpy()
    same = rng.uniform(size=k) < 0.45
    wt = [f"Министърът обяви нови мерки за цените номер {i}" for i in range(k)]
    yt = [w if s else f"Нови мерки срещу цените обяви министърът {i}" for i, (w, s) in enumerate(zip(wt, same))]
    pairs = pd.DataFrame({"yt_id": [f"youtube:{i}" for i in range(k)], "pub_id": web_ids, "медия": rng.choice(outlets[:11], k),
                          "yt_published": pd.Timestamp("2025-01-01", tz="UTC"), "web_published": pd.Timestamp("2025-01-01", tz="UTC"),
                          "разлика_часове": rng.uniform(0, 24, k), "jaccard": np.where(same, 1.0, rng.uniform(0.2, 1, k)),
                          "близост": np.where(same, 1.0, rng.uniform(0.6, 1, k)), "yt_title": yt, "web_title": wt,
                          "image_path": "", "views": rng.lognormal(7, 2, k), "age_days": rng.uniform(1, 700, k), "идентично": same})
    pairs.to_parquet(root / "data" / "interim" / "matched_pairs.parquet", index=False)
    d = pairs.copy()
    d["съгласуваност"] = rng.normal(0.26, 0.03, k).astype("float32")
    d["Δ дисонанс"] = (1 - d["съгласуваност"]).astype("float32")
    d["подгрупа"] = "x"
    d.to_parquet(root / "data" / "interim" / "dissonance_pairs.parquet", index=False)
    for name in ("теми_facebook_w48_t0.80.parquet", "теми_youtube_w48_t0.80.parquet",
                 "области_k20_paraphrase-multilingual-MiniLM-L12-v2_facebook+youtube.parquet",
                 "web.parquet", "facebook.parquet", "youtube.parquet", "речник_леми.parquet"):
        pd.DataFrame({"item_id": ["a"], "x": [1]}).to_parquet(root / "data" / "interim" / name, index=False)
    (root / "data" / "interim" / "области_k20_paraphrase-multilingual-MiniLM-L12-v2_facebook+youtube_етикети.csv").write_text("област,етикет\n", encoding="utf-8")
    (root / "data" / "cache" / "embeddings.sqlite").write_bytes(b"x")
    f1 = root / "outputs" / "tables" / "F1_20260912-185406"
    f1.mkdir(parents=True, exist_ok=True)
    months = pd.period_range("2023-07", "2026-06", freq="M").astype(str)
    rows = [{"страница": o, "месец": m, "n": int(rng.integers(40, 900)), "натоварване": rng.normal(), "негативност": rng.normal(),
             "възбуда": rng.normal()} for o in outlets for m in months]
    pd.DataFrame(rows).to_csv(f1 / "динамика_по_медия_и_месец_без_1_клетки_под_30.csv", index=False, encoding="utf-8-sig")
    ref = root / "outputs" / "дисертация"
    ref.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"експеримент": ["E3"], "заглавие": ["x"], "метрика": ["n"], "стойност": [1.0]}).to_csv(ref / "метрики.csv", index=False, encoding="utf-8-sig")
    print("готово:", root)


if __name__ == "__main__":
    main(sys.argv[1])
