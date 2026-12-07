"""Конструктни индекси и месечни клетки „платформа × медия × месец“.

Дефиницията е тази на вариант 1 (`pipeline.construct_scores_frame`): индексът
на конструкта е средната на стандартизираните му съставки, а стандартизацията
е върху цялата основна таблица (всички платформи заедно), за да са стойностите
сравними между медии и платформи.

S2, S10 и S9 работят върху месечни средни. Затова индексите се свеждат веднъж
до клетки (сума, брой валидни стойности и брой публикации) и трите експеримента
четат една и съща малка таблица. Основната таблица се чете колона по колона, а
не цялата наведнъж.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Data
from .features import CONSTRUCT_INDICES, TIMEZONE, feature_columns


CACHE_VERSION = 3      # сменя се при промяна на начина, по който се строят клетките


def _months(published_at: pd.Series) -> pd.Series:
    local = pd.to_datetime(published_at, utc=True).dt.tz_convert(TIMEZONE)
    return local.dt.strftime("%Y-%m")


def monthly_cells(data: Data, log=print) -> pd.DataFrame:
    """Таблица с по един ред за всяка клетка платформа × медия × месец.

    Колони: platform, медия, месец, n (публикации) и за всеки конструкт
    „<конструкт>|сума“ и „<конструкт>|брой“ (валидни стойности).
    """
    cache_dir = data.cfg.root / "data" / "междинни"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"проба{data.sample}" if data.sample else "пълно"
    cache = cache_dir / f"клетки_конструкти_в{CACHE_VERSION}_{tag}.parquet"
    frame_path = data.path("frame")
    stamp = f"{frame_path.stat().st_size}-{int(frame_path.stat().st_mtime)}"
    stamp_file = cache_dir / f"{cache.stem}.stamp"
    if cache.exists() and stamp_file.exists() and stamp_file.read_text() == stamp:
        cached = pd.read_parquet(cache)
        if {"platform", "медия", "месец", "n"} <= set(cached.columns):
            return cached

    usable, _ = feature_columns(frame_path)
    base = data.read("frame", ["platform", "outlet_name", "published_at"])
    # ключовете се държат като категории: при милиони редове това пести памет
    keys = pd.DataFrame({
        "platform": base["platform"].astype(str).astype("category"),
        "медия": base["outlet_name"].astype(str).astype("category"),
        "месец": _months(base["published_at"]).astype("category"),
    })
    del base
    grouped = keys.groupby(["platform", "медия", "месец"], sort=True, observed=True)
    group_id = grouped.ngroup().to_numpy()
    cells = grouped.size().reset_index(name="n")
    for c in ("platform", "медия", "месец"):
        cells[c] = cells[c].astype(str)
    del keys, grouped

    for construct, columns in CONSTRUCT_INDICES.items():
        present = [c for c in columns if c in usable]
        if not present:
            continue
        log(f"  конструкт „{construct}“ ({len(present)} признака)")
        block = data.read("frame", present).astype(float)
        # стандартизация върху цялата таблица; при проба – върху извадката
        z = (block - block.mean()) / block.std().replace(0, np.nan)
        score = z.mean(axis=1).to_numpy()
        del block, z
        ok = np.isfinite(score)
        cells[f"{construct}|сума"] = np.bincount(group_id[ok], weights=score[ok], minlength=len(cells))
        cells[f"{construct}|брой"] = np.bincount(group_id[ok], minlength=len(cells))

    cells.to_parquet(cache, index=False)
    stamp_file.write_text(stamp)
    return cells


def construct_names(cells: pd.DataFrame) -> list[str]:
    return [c[:-5] for c in cells.columns if c.endswith("|сума")]


def cell_means(cells: pd.DataFrame, constructs: list[str] | None = None) -> pd.DataFrame:
    """Средната на всеки конструкт в клетката (NaN, ако няма валидни стойности)."""
    constructs = constructs or construct_names(cells)
    out = cells[["platform", "медия", "месец", "n"]].copy()
    for c in constructs:
        cnt = cells[f"{c}|брой"].to_numpy(float)
        out[c] = np.where(cnt > 0, cells[f"{c}|сума"].to_numpy(float) / np.where(cnt > 0, cnt, 1), np.nan)
    return out


def monthly_means(cells: pd.DataFrame, constructs: list[str]) -> pd.DataFrame:
    """Месечната средна по публикации (всички медии заедно) и броят публикации."""
    cols = {f"{c}|сума": "sum" for c in constructs} | {f"{c}|брой": "sum" for c in constructs} | {"n": "sum"}
    g = cells.groupby("месец", sort=True).agg(cols)
    out = pd.DataFrame({"n": g["n"]})
    for c in constructs:
        out[c] = np.where(g[f"{c}|брой"] > 0, g[f"{c}|сума"] / g[f"{c}|брой"].where(g[f"{c}|брой"] > 0, 1), np.nan)
    return out
