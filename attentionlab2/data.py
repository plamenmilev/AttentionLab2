"""Достъп до снимката на входа.

Основната таблица е 760 MB и съдържа текстове, поради което винаги се четат
само нужните колони и, когато може, само нужните редове (филтър по платформа).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .config import Config


class Data:
    def __init__(self, cfg: Config, sample: int | None = None, checks: bool = False):
        self.cfg = cfg
        self.sample = sample          # брой редове при проба; None = пълно пускане
        self.checks = checks          # True = изчисляват се и проверките извън списъка на познатите методи
        self.used: set[str] = set()   # кои входни файлове е чел експериментът

    # ------------------------------------------------------------------
    def path(self, key: str) -> Path:
        self.used.add(key)
        return self.cfg.input_path(key)

    def columns(self, key: str) -> list[str]:
        return pq.ParquetFile(self.path(key)).schema_arrow.names

    def rows(self, key: str) -> int:
        return pq.ParquetFile(self.path(key)).metadata.num_rows

    def read(self, key: str, columns: list[str] | None = None,
             platforms: list[str] | None = None, flt=None,
             sample: bool = True) -> pd.DataFrame:
        """Чете колони от входен файл.

        platforms – остават само редовете с тази стойност на `platform`
        (филтърът се прилага при четенето, преди данните да влязат в паметта).
        flt       – произволен израз на pyarrow.dataset.
        sample    – при проба връща случайна извадка (seed от конфигурацията);
                    при пълно пускане параметърът няма действие.
        """
        path = self.path(key)
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, usecols=columns)
        dset = ds.dataset(path, format="parquet")
        expr = flt
        if platforms is not None:
            p = ds.field("platform").isin(platforms)
            expr = p if expr is None else (expr & p)
        # низовете стават категории – пести памет при милиони редове
        df = dset.to_table(columns=columns, filter=expr).to_pandas(strings_to_categorical=True)
        if self.sample and sample and len(df) > self.sample:
            idx = np.random.default_rng(self.cfg.seed).choice(len(df), self.sample, replace=False)
            df = df.iloc[np.sort(idx)].reset_index(drop=True)
        return df
