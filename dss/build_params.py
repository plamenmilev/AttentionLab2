"""Изгражда dss/параметри.json от входа на AttentionLab2 и от изходите на C2.

Средните и отклоненията на шестте признака и на Δ се изчисляват върху същите
двойки и по същия начин, както в C2 (c2_capital.py, метод run); коефициентите
и границите на мрежата се четат от изходите на C2 (седмото замразяване).

    python -B -m dss.build_params            пълно изграждане (на машината на автора)
    python -B -m dss.build_params --sample 2000   проба -> параметри_проба.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from .model import C2_SOURCE, DSS, PARAMS_FILE, ROOT, c2_constants

IN = ROOT / "data" / "вход"
C2_TABLES = ROOT / "outputs" / "вариант2" / "таблици" / "C2"
C2_DATA = ROOT / "outputs" / "вариант2" / "данни" / "В2_C2_данни.csv"
SEED = 42


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def c2_frame(intensity: list[str], sample: int | None = None, extra: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Двойките на C2 и признаците на уеб заглавията им (както в c2_capital.py)."""
    pairs = pd.read_parquet(IN / "dissonance_pairs.parquet")
    for c in ("pub_id", "медия"):
        pairs[c] = pairs[c].astype(str)
    frame = pairs.dropna(subset=["views", "Δ дисонанс"]).copy()
    if sample:
        frame = frame.sample(min(sample, len(frame)), random_state=SEED)
    ids = frame["pub_id"].unique().tolist()
    web = ds.dataset(IN / "analysis_frame.parquet", format="parquet").to_table(
        columns=["item_id"] + list(extra) + intensity,
        filter=(ds.field("platform") == "web") & ds.field("item_id").isin(ids)).to_pandas()
    web["item_id"] = web["item_id"].astype(str)
    web = web.drop_duplicates("item_id").set_index("item_id")
    feats = web.reindex(frame["pub_id"].to_numpy()).set_axis(frame.index)
    return frame, feats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=None, help="само за проба: брой двойки")
    args = ap.parse_args(argv)

    k = c2_constants()
    intensity = k["INTENSITY"]
    frame, feats = c2_frame(intensity, args.sample)
    raw = feats[intensity].fillna(0.0)

    coef_table = pd.read_csv(C2_TABLES / "В2_C2_Coefficients.csv", index_col=0, encoding="utf-8-sig")
    coef = {term: float(coef_table.loc[term, "B"]) for term in k["TERMS"]}
    zone = pd.read_csv(C2_TABLES / "В2_C2_Зона_около_оптимума.csv", encoding="utf-8-sig").set_index("показател")["стойност"]
    model_rows = pd.read_csv(C2_DATA, encoding="utf-8-sig", usecols=["медия", "E"])
    yt = pd.to_datetime(frame["yt_published"], errors="coerce", utc=True)

    params = {
        "intensity": intensity,
        "feature_mean": {c: float(raw[c].mean()) for c in intensity},
        "feature_sd": {c: float(raw[c].std()) for c in intensity},
        "delta_mean": float(frame["Δ дисонанс"].mean()),
        "delta_sd": float(frame["Δ дисонанс"].std()),
        "coef": coef,
        "grid_e": [float(zone["мрежа: E от"]), float(zone["мрежа: E до"])],
        "grid_d": [float(zone["мрежа: Δ от"]), float(zone["мрежа: Δ до"])],
        "lambda_base": [k["LAMBDA_E"], k["LAMBDA_D"]],
        "zone_share": k["ZONE_SHARE"],
        "scope": {
            "двойки за стандартизацията": int(len(frame)),
            "двойки в модела на C2": int(len(model_rows)),
            "оператори": int(model_rows["медия"].nunique()),
            "видео от": str(yt.min().date()) if yt.notna().any() else "",
            "видео до": str(yt.max().date()) if yt.notna().any() else "",
            "уеб публикации без признаци (приети за нула, както в C2)": int(feats[intensity[0]].isna().sum()),
            "проба": bool(args.sample),
        },
        "sources": {
            "изградено": dt.datetime.now().isoformat(timespec="seconds"),
            **{str(p.relative_to(ROOT)): sha256(p) for p in (
                IN / "dissonance_pairs.parquet", C2_TABLES / "В2_C2_Coefficients.csv",
                C2_TABLES / "В2_C2_Зона_около_оптимума.csv", C2_DATA, C2_SOURCE)},
        },
    }
    out = DSS / "параметри_проба.json" if args.sample else PARAMS_FILE
    out.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"записано: {out}")
    print(json.dumps(params["scope"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
