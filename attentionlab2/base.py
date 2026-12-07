"""Базов клас на експеримент и регистър.

Един експеримент = един модул = един познат метод. Кодовете (E3, E4, S10 …)
са същите като във вариант 1, за да се сравнява ред по ред.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .data import Data

REGISTRY: dict[str, type["Experiment"]] = {}


def register(cls):
    REGISTRY[cls.id] = cls
    return cls


@dataclass
class Result:
    # метрики: (разрез, име, стойност) – отиват в метрики.csv; разрезът е платформата
    # („facebook“, „youtube“) или празен низ за всички наблюдения, както във вариант 1
    metrics: list[tuple[str, str, object]] = field(default_factory=list)
    # таблици във вида на SPSS: име -> таблица
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    # точният набор от данни, върху който е смятано (изнася се като .csv)
    dataset: pd.DataFrame | None = None
    # бележки: филтри, изключени наблюдения, отклонения от вариант 1
    notes: list[str] = field(default_factory=list)
    check_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    check_metrics: list[tuple[str, str, object]] = field(default_factory=list)
    check_notes: list[str] = field(default_factory=list)

    def metric(self, name: str, value, variant: str = "") -> None:
        self.metrics.append((variant, name, value))

    def table(self, name: str, df: pd.DataFrame) -> None:
        self.tables[name] = df

    def note(self, text: str) -> None:
        self.notes.append(text)

    # ---- проверки извън списъка на познатите методи (само при пускане с --checks) ----
    # Записват се в отделна папка (outputs\...\проверки) и не са резултати на вариант 2.
    def check_table(self, name: str, df: pd.DataFrame) -> None:
        self.check_tables[name] = df

    def check_metric(self, name: str, value, variant: str = "") -> None:
        self.check_metrics.append((variant, name, value))

    def check_note(self, text: str) -> None:
        self.check_notes.append(text)


class Experiment:
    id: str = ""
    title: str = ""            # заглавие, както във вариант 1
    question: str = ""         # въпросът, който се проверява
    method: str = ""           # познатият метод във вариант 2
    v1_method: str = ""        # методът във вариант 1 (за сравнителната таблица)
    v1_module: str = ""        # модулът на вариант 1, от който са взети извадката и дефинициите
    defaults: dict = {}

    def run(self, data: Data, **params) -> Result:  # pragma: no cover
        raise NotImplementedError
