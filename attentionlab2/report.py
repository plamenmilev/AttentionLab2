"""Запис на резултатите: таблици, набор от данни, метрики, провенанс.

Всеки файл носи означението „Вариант 2“ (представка В2_ в името и колона
„вариант“ в метриките). Пробите върху извадка отиват в отделна папка и носят
означение „проба“, за да не се смесят с числата от пълното пускане.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import VARIANT, __version__
from .base import Experiment, Result
from .config import Config
from .snapshot import input_hashes


# ----------------------------------------------------------------------------
def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "да" if v else "не"
    if isinstance(v, (int, np.integer)):
        return f"{int(v)}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if v == int(v) and abs(v) < 1e15:
            return f"{int(v)}"
        if abs(v) < 1e-4 or abs(v) >= 1e7:
            return f"{v:.4g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v).replace("|", "/") for v in row) + " |")
    return "\n".join(lines)


def _slug(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")


def code_fingerprint(root: Path) -> str:
    """Отпечатък на кода: запис в git, ако има, иначе SHA-256 върху .py файловете и конфигурацията."""
    head = root / ".git" / "HEAD"
    commit = ""
    try:
        if head.exists():
            ref = head.read_text(encoding="utf-8").strip()
            if ref.startswith("ref:"):
                rf = root / ".git" / ref.split(" ", 1)[1]
                commit = rf.read_text(encoding="utf-8").strip()[:7] if rf.exists() else ""
            else:
                commit = ref[:7]
    except OSError:
        commit = ""
    h = hashlib.sha256()
    files = sorted(list((root / "attentionlab2").rglob("*.py")) + [root / "config.yaml", root / "run_experiments.py"])
    for f in files:
        if f.exists():
            h.update(f.name.encode("utf-8"))
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return (f"git {commit}; " if commit else "без запис в git; ") + f"код sha256 {h.hexdigest()[:12]}"


# ----------------------------------------------------------------------------
def write_result(cfg: Config, exp: Experiment, res: Result, params: dict, sample: int | None,
                 seconds: float, used_inputs: list[str]) -> Path:
    out = cfg.output_dir(bool(sample))
    mode = f"проба ({sample} реда)" if sample else "пълно пускане"
    tdir = out / "таблици" / exp.id
    tdir.mkdir(parents=True, exist_ok=True)
    (out / "данни").mkdir(parents=True, exist_ok=True)

    # --- таблици: по един .csv и един общ .xlsx ---
    written = set()
    for name, df in res.tables.items():
        target = tdir / f"В2_{exp.id}_{_slug(name)}.csv"
        df.to_csv(target, index=False, encoding="utf-8-sig")
        written.add(target.name)
    _remove_stale(tdir, f"В2_{exp.id}_*.csv", written)
    try:
        with pd.ExcelWriter(tdir / f"В2_{exp.id}.xlsx") as xw:
            for i, (name, df) in enumerate(res.tables.items(), 1):
                sheet = re.sub(r"[\[\]\*\?/\\:]", " ", name)[:28] or f"таблица {i}"
                df.to_excel(xw, sheet_name=f"{i} {sheet}"[:31], index=False)
    except Exception as e:  # Excel е удобство, не условие
        res.note(f"Файлът .xlsx не е записан: {e}")

    # --- точният набор от данни ---
    if res.dataset is not None:
        res.dataset.to_csv(out / "данни" / f"В2_{exp.id}_данни.csv", index=False, encoding="utf-8-sig")

    # --- отчет за четене ---
    md = [f"# {VARIANT} · {exp.id} · {exp.title}", "",
          f"**Режим:** {mode}  ", f"**Въпрос:** {exp.question}  ",
          f"**Метод (вариант 2):** {exp.method}  ", f"**Метод във вариант 1:** {exp.v1_method}  ",
          f"**Извадка и дефиниции от:** `{exp.v1_module}` (вариант 1, запис {cfg.raw['v1']['commit']})  ",
          f"**Параметри:** `{json.dumps(params, ensure_ascii=False)}`", ""]
    if res.metrics:
        md += ["## Метрики", "", to_markdown(pd.DataFrame(
            [{"разрез": v or "всички", "метрика": n, "стойност": val} for v, n, val in _triples(res)])), ""]
    for name, df in res.tables.items():
        md += [f"## {name}", "", to_markdown(df), ""]
    if res.notes:
        md += ["## Бележки", ""] + [f"- {n}" for n in res.notes] + [""]
    (tdir / f"В2_{exp.id}.md").write_text("\n".join(md), encoding="utf-8")

    _merge_metrics(out / "метрики.csv", exp, list(_triples(res)), mode)
    _write_checks(cfg, out, exp, res, mode)
    _append_provenance(cfg, out / "провенанс.csv", exp, params, mode, seconds, used_inputs, res)
    return tdir


def _triples(res: Result):
    for item in res.metrics:
        if len(item) == 3:
            yield item
        else:
            yield ("", item[0], item[1])


def _remove_stale(folder: Path, pattern: str, keep: set[str]) -> None:
    """Маха таблици от предишно пускане, които сегашното не е произвело."""
    for old in folder.glob(pattern):
        if old.name not in keep:
            try:
                old.unlink()
            except OSError:
                pass


CHECKS_HEADER = ("Проверки с методи извън списъка на познатите методи. Не са резултати на вариант 2 и не се "
                 "цитират като такива; служат само за обяснение на разликите спрямо вариант 1.")


def _write_checks(cfg: Config, out: Path, exp: Experiment, res: Result, mode: str) -> None:
    """Проверките отиват в отделна папка: outputs\\...\\проверки."""
    if not (res.check_tables or res.check_metrics or res.check_notes):
        return
    cdir = out / "проверки" / "таблици" / exp.id
    cdir.mkdir(parents=True, exist_ok=True)
    written = set()
    for name, df in res.check_tables.items():
        target = cdir / f"В2_{exp.id}_{_slug(name)}.csv"
        df.to_csv(target, index=False, encoding="utf-8-sig")
        written.add(target.name)
    _remove_stale(cdir, f"В2_{exp.id}_*.csv", written)
    md = [f"# {VARIANT} · {exp.id} · проверки (не се цитират)", "", CHECKS_HEADER, "", f"**Режим:** {mode}", ""]
    if res.check_metrics:
        md += ["## Метрики на проверките", "", to_markdown(pd.DataFrame(
            [{"разрез": v or "всички", "метрика": n, "стойност": val} for v, n, val in res.check_metrics])), ""]
    for name, df in res.check_tables.items():
        md += [f"## {name}", "", to_markdown(df), ""]
    if res.check_notes:
        md += ["## Бележки", ""] + [f"- {n}" for n in res.check_notes] + [""]
    (cdir / f"В2_{exp.id}_проверки.md").write_text("\n".join(md), encoding="utf-8")
    _merge_metrics(out / "проверки" / "метрики_проверки.csv", exp, list(res.check_metrics), mode)


def _merge_metrics(path: Path, exp: Experiment, triples: list, mode: str) -> None:
    """метрики.csv – същите колони като във вариант 1 плюс „вариант“ и „режим“."""
    cols = ["вариант", "режим", "експеримент", "заглавие", "метрика", "стойност"]
    old = pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame(columns=cols)
    base_id = old["експеримент"].astype(str).str.split(" · ").str[0] if len(old) else pd.Series(dtype=str)
    old = old[base_id != exp.id] if len(old) else old
    new = pd.DataFrame(
        [{"вариант": VARIANT, "режим": mode,
          "експеримент": f"{exp.id} · {v}" if v else exp.id,
          "заглавие": exp.title, "метрика": n, "стойност": val} for v, n, val in triples],
        columns=cols)
    out = pd.concat([old, new], ignore_index=True) if len(old) else new
    out.to_csv(path, index=False, encoding="utf-8-sig")


def _append_provenance(cfg: Config, path: Path, exp: Experiment, params: dict, mode: str,
                       seconds: float, used_inputs: list[str], res: Result) -> None:
    import scipy
    import statsmodels
    row = {
        "вариант": VARIANT,
        "експеримент": exp.id,
        "дата": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "режим": mode,
        "метод": exp.method,
        "параметри": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "случайно_начало": cfg.seed,
        "код": code_fingerprint(cfg.root),
        "версия": __version__,
        "вход": json.dumps(input_hashes(cfg, sorted(used_inputs)), ensure_ascii=False),
        "вариант1_запис": cfg.raw["v1"]["commit"],
        "наблюдения": len(res.dataset) if res.dataset is not None else "",
        "секунди": round(seconds, 1),
        "среда": f"Python {platform.python_version()}; pandas {pd.__version__}; numpy {np.__version__}; "
                 f"scipy {scipy.__version__}; statsmodels {statsmodels.__version__}; {platform.system()}",
    }
    row["проверки"] = "да" if (res.check_tables or res.check_metrics) else "не"
    new_row = pd.DataFrame([{k: str(v) for k, v in row.items()}])
    if path.exists():
        # файлът се пренаписва, за да може нова колона да се добави към стари редове
        old = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        new_row = pd.concat([old, new_row], ignore_index=True).fillna("")
    new_row.to_csv(path, index=False, encoding="utf-8-sig")
