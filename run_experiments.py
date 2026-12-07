"""Изпълнение на експериментите на вариант 2.

    python run_experiments.py --list              # списък на експериментите
    python run_experiments.py E3 E4               # избрани експерименти, пълно пускане
    python run_experiments.py --pilot             # пилотът от етап 2
    python run_experiments.py --all               # всички налични
    python run_experiments.py E3 --sample 60000   # проба върху извадка (отива в outputs\\проба)
    python run_experiments.py --compare           # сравнителната таблица от наличните резултати
    python run_experiments.py --pilot --checks    # и проверките с методи извън списъка (outputs\\...\\проверки)
    python run_experiments.py --figures           # фигурите от готовите таблици (outputs\\...\\фигури)

Пълните пускания се правят на работната станция. Пробите (--sample) са само за
проверка на кода и резултатите им не се цитират.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

from attentionlab2 import VARIANT, safe_console
from attentionlab2.base import REGISTRY
from attentionlab2.config import load_config
from attentionlab2.data import Data
from attentionlab2.report import write_result
from attentionlab2 import experiments  # noqa: F401  (регистрира модулите)

PILOT = ["E4", "E3", "S2", "S10", "S9", "E5", "C2", "E1", "E2", "A2"]
STAGE4 = ["C1", "S3", "S6", "E7", "S4", "S7", "E6", "S8", "E4A", "E5T", "A1", "B1", "B2", "S5", "S1"]      # етап 4; допълва се на партиди


def main(argv=None) -> int:
    safe_console()
    ap = argparse.ArgumentParser(description=f"AttentionLab2 – {VARIANT}")
    ap.add_argument("ids", nargs="*", help="кодове на експерименти (E3, E4, S10 …)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="експериментите от етап 2")
    ap.add_argument("--stage4", action="store_true", help="експериментите от етап 4 (готовите дотук)")
    ap.add_argument("--compare", action="store_true", help="съставя сравнителната таблица")
    ap.add_argument("--figures", action="store_true",
                    help="рисува фигурите от готовите таблици (след експериментите; нови изчисления няма)")
    ap.add_argument("--sample", type=int, default=None, help="проба върху толкова реда")
    ap.add_argument("--checks", action="store_true",
                    help="изчислява и проверките с методи извън списъка (отиват в отделна папка, не се цитират)")
    ap.add_argument("--v1", help="път до папката на вариант 1 (само за четене)")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.v1)

    if a.list:
        for k, cls in REGISTRY.items():
            print(f"{k:<4} {cls.title}\n     метод: {cls.method}")
        return 0

    ids = list(a.ids)
    if a.pilot:
        ids += [i for i in PILOT if i in REGISTRY and i not in ids]
    if a.stage4:
        ids += [i for i in STAGE4 if i in REGISTRY and i not in ids]
    if a.all:
        ids += [i for i in REGISTRY if i not in ids]
    unknown = [i for i in ids if i not in REGISTRY]
    if unknown:
        print(f"Няма такива експерименти: {', '.join(unknown)}. Налични: {', '.join(REGISTRY)}")
        return 2

    failed = []
    for i in ids:
        exp = REGISTRY[i]()
        data = Data(cfg, sample=a.sample, checks=a.checks)
        params = dict(exp.defaults)
        t0 = time.time()
        print(f"[{i}] {exp.title} …", flush=True)
        try:
            res = exp.run(data, **params)
            where = write_result(cfg, exp, res, params, a.sample, time.time() - t0, sorted(data.used))
            print(f"[{i}] готово за {time.time() - t0:.0f} s -> {where}", flush=True)
        except Exception:
            failed.append(i)
            traceback.print_exc()
            print(f"[{i}] НЕУСПЕШНО", flush=True)

    if a.compare or (a.pilot and not a.sample):
        from attentionlab2.compare import build_comparison
        path = build_comparison(cfg, sample=bool(a.sample))
        print(f"Сравнителна таблица: {path}")
    if a.compare or (a.stage4 and not a.sample):
        from attentionlab2.compare_stage4 import build_comparison as build_stage4
        path4 = build_stage4(cfg, sample=bool(a.sample))
        if path4:
            print(f"Сравнителна таблица, етап 4: {path4}")

    if a.figures:
        try:
            from attentionlab2.figures import build_figures
            print(f"Фигури: {build_figures(cfg, sample=bool(a.sample))}")
        except ImportError as e:
            failed.append("фигури")
            print(f"Фигурите не са съставени: липсва пакет ({e}). Инсталира се с: python -m pip install matplotlib")

    if failed:
        print(f"Неуспешни: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
