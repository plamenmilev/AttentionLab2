"""Контролно възпроизвеждане (етап 1).

Проверява дали снимката на входа отговаря на замразената батерия на вариант 1:
от снимката, със същите дефиниции като във вариант 1, трябва да се получат

  * E3: n = 612 392, R² на линейния и на квадратичния модел, β₂;
  * E4: асиметрията на негативността δ = −0,0229 (общо и по платформи).

Дефинициите са прочетени от `e04_cognitive_load.py` (E3) и
`e05_affect_curiosity.py` (E4) на вариант 1 и са написани тук наново; кодът на
вариант 1 не се внася. Числата на вариант 1 се вземат от копието на
`метрики.csv` в data\\еталон и не се преизчисляват.

    python -m attentionlab2.control
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import stats
from .config import load_config
from .data import Data
from .report import to_markdown

TARGET = "y_age_adjusted"


def reference(cfg) -> dict[tuple[str, str], float]:
    df = pd.read_csv(cfg.reference_dir / "метрики.csv", encoding="utf-8-sig")
    return {(r["експеримент"], r["метрика"]): float(r["стойност"]) for _, r in df.iterrows()}


def run(cfg, log=print) -> pd.DataFrame:
    data = Data(cfg)
    ref = reference(cfg)
    frame = data.read("frame", ["platform", "outlet_name", "t_lix", "t_valence", TARGET])
    log(f"Редове в основната таблица: {len(frame):,}".replace(",", " "))
    rows = []

    def add(exp, metric, got, exact=True):
        want = ref.get((exp, metric), np.nan)
        diff = got - want
        # метрики.csv закръгля част от стойностите до 4 знака; n е цяло число
        tol = 0.5e-4 if not exact else max(1e-9, abs(want) * 1e-6)
        rows.append({"експеримент": exp, "метрика": metric, "вариант 1 (еталон)": want,
                     "от снимката": got, "разлика": diff,
                     "съвпада": bool(np.isfinite(want) and abs(diff) <= tol)})

    # ---- E3: линеен и квадратичен модел, центрирани по източник ----
    for label, part in [("E3", frame), ("E3 · facebook", frame[frame["platform"] == "facebook"]),
                        ("E3 · youtube", frame[frame["platform"] == "youtube"])]:
        work = part[["t_lix", TARGET, "outlet_name", "platform"]].dropna()
        g = work.groupby("outlet_name", observed=True)
        x = work["t_lix"].to_numpy(float) - g["t_lix"].transform("mean").to_numpy(float)
        y = work[TARGET].to_numpy(float) - g[TARGET].transform("mean").to_numpy(float)
        ce = stats.curve_estimation(x, y)
        lin, quad = ce["fits"]["Linear"], ce["fits"]["Quadratic"]
        add(label, "n", float(len(work)))
        add(label, "R² линеен", lin.r2)
        add(label, "R² квадратичен", quad.r2)
        add(label, "β₂ (квадратичен член)", float(quad.b[1]))

    # ---- E4: асиметрия на негативността ----
    work = frame.dropna(subset=[TARGET])
    for label, part in [("E4", work), ("E4 · facebook", work[work["platform"] == "facebook"]),
                        ("E4 · youtube", work[work["platform"] == "youtube"])]:
        neg = part.loc[part["t_valence"] < 0, TARGET]
        pos = part.loc[part["t_valence"] > 0, TARGET]
        mw = stats.mann_whitney(neg, pos, labels=("отрицателна", "положителна"))
        add(label, "асиметрия негативност (δ)", mw["delta"])

    table = pd.DataFrame(rows)
    return table


def main(argv=None) -> int:
    from . import safe_console
    safe_console()
    import argparse
    ap = argparse.ArgumentParser(description="Контролно възпроизвеждане на числа от вариант 1")
    ap.add_argument("--v1")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.v1)
    table = run(cfg)
    ok = bool(table["съвпада"].all())
    out = cfg.root / "docs"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "контролно_възпроизвеждане.csv", index=False, encoding="utf-8-sig")
    text = ["# Контролно възпроизвеждане (етап 1)", "",
            "Числата в колоната „вариант 1 (еталон)“ са от `метрики.csv` на замразената батерия "
            "от 15.09.2026 г. и не са преизчислявани. Колоната „от снимката“ е изчислена от "
            "`data\\вход` със същите дефиниции.", "",
            to_markdown(table), "",
            "**Извод:** " + ("снимката отговаря на замразената батерия." if ok else
                             "ИМА РАЗМИНАВАНЕ – работата спира, докато се изясни защо."), ""]
    (out / "контролно_възпроизвеждане.md").write_text("\n".join(text), encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", lambda v: f"{v:.10g}")
    print(table.to_string(index=False))
    print("\nСЪВПАДА" if ok else "\nИМА РАЗМИНАВАНЕ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
