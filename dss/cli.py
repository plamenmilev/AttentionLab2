"""Оценка от командния ред: едно изображение и едно или няколко заглавия.

    python -B -m dss.cli --image миниатюра.jpg "Заглавие 1" "Заглавие 2"
    python -B -m dss.cli --delta-raw 0.72 "Заглавие"      (без модели: дадено разминаване)

Изходът подрежда алтернативите по π при работната допустима загуба.
"""
from __future__ import annotations

import argparse

from .model import LABELS, PARAMS_FILE, Embedder, Lexicon, Params, config_vectors, evaluate, rank_key, regions, v1_root


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("titles", nargs="+", help="едно или няколко заглавия за една и съща миниатюра")
    ap.add_argument("--image", help="път до миниатюрата")
    ap.add_argument("--text", default="", help="по желание: началото на текста (до 600 знака)")
    ap.add_argument("--delta-raw", type=float, default=None, help="разминаване, ако няма изображение (за проверка)")
    ap.add_argument("--params", default=None, help="файл с параметри (по подразбиране dss/параметри.json)")
    ap.add_argument("--v1", default=None)
    args = ap.parse_args(argv)

    p = Params.load(args.params or PARAMS_FILE)
    lex = Lexicon(v1_root(args.v1))
    if args.delta_raw is not None:
        raws = [args.delta_raw] * len(args.titles)
    else:
        if not args.image:
            ap.error("нужна е --image или --delta-raw")
        vec = config_vectors()
        emb = Embedder(vec["clip_text_model"], vec["clip_image_model"])
        raws = list(emb.dissonance(args.titles, [args.image] * len(args.titles)))
    region = regions(p)
    results = [evaluate(p, lex, t, r, args.text, region) for t, r in zip(args.titles, raws)]
    results.sort(key=rank_key)
    for k, r in enumerate(results, 1):
        print(f"{k}. {r.title}")
        print(f"   E = {r.E:+.3f} SD   Δ = {r.Δ:+.3f} SD   π = {r.pi:.2f} (α = 0.30)   π = {r.pi_strict:.2f} (α = 0.05)")
        print(f"   {r.message}")
        if r.gap:
            print(f"   разстояние до областта с π = 1: {r.gap['разстояние (SD)']:.2f} SD")
        parts = ", ".join(f"{k2} {v:+.3f}" for k2, v in r.e_parts.items() if abs(v) > 1e-9)
        print(f"   принос към E: {parts}")
    print()
    for v in LABELS.values():
        print(v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
