"""Проверки на прототипа срещу изходите на C2 и срещу числата в т. 5.2 и Приложение 15.

    python -B -m dss.check                 пълни проверки (на машината на автора)
    python -B -m dss.check --sample 2000   проба; изходите отиват в dss/изходи/проба

1. E: шестте признака, изчислени наново от заглавието и текста по правилата на
   вариант 1, срещу записаните в основната таблица; E срещу В2_C2_данни.csv.
2. Δ: разминаването, изчислено наново с двата модела, срещу „Δ дисонанс“ в
   двойките (по подразбиране върху 1 000 случайни двойки; --delta 0 го пропуска).
3. π: обвивката, областта с π = 1 и Таблица П15.2, с оптимум по (5.4) и с
   оптимум от мрежата 120 × 120, по правилото в труда и с едностранната ос Δ.
4. Как се разпределят действителните двойки на C2 по трите степени на правилото.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build_params import C2_DATA, IN, SEED, c2_frame
from .model import (ALPHA_WORK, DSS, PARAMS_FILE, Embedder, Lexicon, Params, c2_constants,
                    config_vectors, inside, lambda_grid, regions, v1_root)

# Числата в труда (т. 5.2, Приложение 15, Фигура 5.5)
THESIS = {
    "П15.2": {0.05: (0.67, False, 0.0009), 0.10: (0.87, False, 0.0034),
              0.20: (0.98, False, 0.0094), 0.30: (1.00, True, 0.0152)},
    "обвивка E": (0.01, 0.80),
    "π = 1 E": (0.09, 0.21),
    "π = 1 Δ": (-0.14, 0.00),
    "π в базовия оптимум": 0.83,
}


def md(df: pd.DataFrame) -> str:
    """Таблица в Markdown без допълнителни пакети."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)) for v in row) + " |")
    return "\n".join(lines)


def check_e(p: Params, lex: Lexicon, sample: int | None) -> tuple[pd.DataFrame, dict]:
    intensity = p.intensity
    frame, feats = c2_frame(intensity, sample, extra=("lang", "title", "text"))
    found = feats[intensity[0]].notna()
    rows = []
    for idx in frame.index[found]:
        f = feats.loc[idx]
        lang = f["lang"] if isinstance(f["lang"], str) and f["lang"] else "bg"
        rows.append(lex.features(f["title"], f["text"], lang))
    new = pd.DataFrame(rows, index=frame.index[found])
    stored = feats.loc[found, intensity].astype(float)
    diff = (new[intensity] - stored).abs()
    per_feature = pd.DataFrame({"признак": intensity,
                                "най-голяма разлика": [float(diff[c].max()) for c in intensity],
                                "редове с разлика > 1e-9": [int((diff[c] > 1e-9).sum()) for c in intensity]})
    # E с параметрите на прототипа срещу E на C2
    raw = feats[intensity].copy()
    raw.loc[found, intensity] = new[intensity]
    raw = raw.fillna(0.0)
    e_new = sum((raw[c] - p.feature_mean[c]) / p.feature_sd[c] for c in intensity if p.feature_sd[c]) / len(intensity)
    c2 = pd.read_csv(C2_DATA, encoding="utf-8-sig", usecols=["yt_id", "pub_id", "E", "Δ"])
    c2["yt_id"], c2["pub_id"] = c2["yt_id"].astype(str), c2["pub_id"].astype(str)
    joined = frame[["yt_id", "pub_id"]].assign(yt_id=lambda x: x["yt_id"].astype(str), E_нов=e_new.to_numpy()).merge(
        c2, on=["yt_id", "pub_id"], how="inner")
    summary = {"двойки": int(len(frame)), "с намерена уеб публикация": int(found.sum()),
               "сравнени с C2": int(len(joined)),
               "най-голяма разлика в E": float((joined["E_нов"] - joined["E"]).abs().max()) if len(joined) else None}
    return per_feature, summary


def check_delta(p: Params, n: int, root: Path) -> dict:
    vec = config_vectors()
    emb = Embedder(vec["clip_text_model"], vec["clip_image_model"])
    pairs = pd.read_parquet(IN / "dissonance_pairs.parquet").dropna(subset=["views", "Δ дисонанс"])
    pairs = pairs if n >= len(pairs) else pairs.sample(n, random_state=SEED)
    raw_root = root / vec.get("raw_dir", r"data\raw").replace("\\", "/")
    paths = [raw_root / str(x).replace("\\", "/") for x in pairs["image_path"]]
    ok = np.array([q.exists() for q in paths])
    titles = pairs.loc[ok, "web_title"].astype(str).tolist()
    new = emb.dissonance(titles, [q for q, b in zip(paths, ok) if b])
    old = pairs.loc[ok, "Δ дисонанс"].to_numpy(float)
    d = np.abs(new - old)
    return {"двойки": int(len(pairs)), "с намерена миниатюра": int(ok.sum()),
            "най-голяма разлика в Δ дисонанс": float(d.max()) if len(d) else None,
            "средна разлика": float(d.mean()) if len(d) else None,
            "дял с разлика под 1e-4": float((d < 1e-4).mean()) if len(d) else None}


def check_pi(p: Params) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Таблица П15.2 и областите: по правилото в труда и с едностранната ос Δ, по (5.4) и по мрежата."""
    rows, reg_rows = [], []
    ge, gd = np.meshgrid(np.linspace(*p.grid_e, 120), np.linspace(*p.grid_d, 120))
    base_e, base_d = 0.23629019701460408, -0.12225288002430879   # оптимумът при базовите λ (В2_C2_Оптимум.csv)
    for one_sided in (False, True):
        rule = "едностранна ос Δ" if one_sided else "както в труда"
        for how in ("analytic", "grid"):
            opt = "по (5.4)" if how == "analytic" else "мрежа 120 × 120"
            for alpha, (t_max, t_core, t_share) in THESIS["П15.2"].items():
                pi = inside(p, ge.ravel(), gd.ravel(), alpha, optimum=how, one_sided=one_sided).mean(axis=0)
                rows.append({"правило": rule, "оптимум": opt, "α": alpha,
                             "най-високо π": round(float(pi.max()), 2), "в труда": t_max,
                             "има област с π = 1": bool((pi == 1).any()), "в труда ": t_core,
                             "дял с π ≥ 0.5": round(float((pi >= 0.5).mean()), 4), "в труда  ": t_share})
            r = regions(p, optimum=how, one_sided=one_sided)
            base_pi = float(inside(p, [base_e], [base_d], ALPHA_WORK, optimum=how, one_sided=one_sided).mean())
            core = r["π = 1"] or {}
            for name, key, thesis in (("обвивка: E от", ("обвивка", "E от"), THESIS["обвивка E"][0]),
                                      ("обвивка: E до", ("обвивка", "E до"), THESIS["обвивка E"][1]),
                                      ("обвивка: Δ от", ("обвивка", "Δ от"), None),
                                      ("обвивка: Δ до", ("обвивка", "Δ до"), None),
                                      ("π = 1: E от", ("π = 1", "E от"), THESIS["π = 1 E"][0]),
                                      ("π = 1: E до", ("π = 1", "E до"), THESIS["π = 1 E"][1]),
                                      ("π = 1: Δ от", ("π = 1", "Δ от"), THESIS["π = 1 Δ"][0]),
                                      ("π = 1: Δ до", ("π = 1", "Δ до"), THESIS["π = 1 Δ"][1])):
                box = r[key[0]] or {}
                reg_rows.append({"правило": rule, "оптимум": opt, "величина": name,
                                 "прототип": box.get(key[1]), "в труда": thesis})
            reg_rows.append({"правило": rule, "оптимум": opt, "величина": "π в базовия оптимум (α = 0.30)",
                             "прототип": base_pi, "в труда": THESIS["π в базовия оптимум"]})
    return pd.DataFrame(rows), pd.DataFrame(reg_rows)


def check_distribution(p: Params, sample: int | None) -> pd.DataFrame:
    """Как се разпределят действителните двойки на C2 по трите степени на правилото."""
    d = pd.read_csv(C2_DATA, encoding="utf-8-sig", usecols=["E", "Δ"])
    if sample:
        d = d.sample(min(sample, len(d)), random_state=SEED)
    rows = []
    for one_sided in (False, True):
        for alpha in (0.05, ALPHA_WORK):
            pi = inside(p, d["E"].to_numpy(float), d["Δ"].to_numpy(float), alpha, one_sided=one_sided).mean(axis=0)
            rows.append({"правило": "едностранна ос Δ" if one_sided else "както в труда", "α": alpha,
                         "двойки": len(d), "π = 0": round(float((pi == 0).mean()), 4),
                         "0 < π < 1": round(float(((pi > 0) & (pi < 1)).mean()), 4),
                         "π = 1": round(float((pi == 1).mean()), 4)})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=None, help="проба: брой двойки за проверката на E")
    ap.add_argument("--delta", type=int, default=1000, help="двойки за проверката на Δ (0 = без нея)")
    ap.add_argument("--v1", default=None, help="папката на вариант 1 (иначе от config.yaml)")
    args = ap.parse_args(argv)

    params_file = DSS / "параметри_проба.json" if args.sample else PARAMS_FILE
    p = Params.load(params_file)
    root = v1_root(args.v1)
    out = DSS / "изходи" / ("проба" if args.sample else "")
    out.mkdir(parents=True, exist_ok=True)
    report = [f"# Проверка на прототипа ({'проба' if args.sample else 'пълна'})", "",
              f"Параметри: `{params_file.name}`; вариант 1: `{root}`.", ""]

    per_feature, e_summary = check_e(p, Lexicon(root), args.sample)
    per_feature.to_csv(out / "В2_DSS_проверка_признаци.csv", index=False, encoding="utf-8-sig")
    report += ["## 1. E", "", md(per_feature), "",
               "```", json.dumps(e_summary, ensure_ascii=False, indent=2), "```", ""]

    if args.delta:
        try:
            d_summary = check_delta(p, args.delta, root)
        except RuntimeError as exc:
            d_summary = {"пропусната": str(exc)}
        report += ["## 2. Δ", "", "```", json.dumps(d_summary, ensure_ascii=False, indent=2), "```", ""]

    table, reg = check_pi(p)
    table.to_csv(out / "В2_DSS_проверка_П15_2.csv", index=False, encoding="utf-8-sig")
    reg.to_csv(out / "В2_DSS_проверка_области.csv", index=False, encoding="utf-8-sig")
    report += ["## 3. π", "", md(table), "", md(reg), ""]

    dist = check_distribution(p, args.sample)
    dist.to_csv(out / "В2_DSS_степени_при_двойките.csv", index=False, encoding="utf-8-sig")
    report += ["## 4. Степените при действителните двойки", "", md(dist), ""]

    (out / "В2_DSS_проверка.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
