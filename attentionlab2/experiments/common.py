"""Общи помощни функции за експериментите."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import Data
from ..features import TARGET, TIMEZONE

PLATFORM_CUTS = [("", None), ("facebook", "facebook"), ("youtube", "youtube")]


def attention_frame(data: Data, columns: list[str], extra: list[str] | None = None) -> pd.DataFrame:
    """Публикациите с измерено внимание (Facebook и YouTube) и поисканите колони.

    Във вариант 1 експериментите E1–E5 работят върху редовете с непразна целева
    променлива; уеб корпусът няма такава. Филтърът по платформа тук само пести
    памет – след него редовете без цел пак се махат, както във вариант 1.
    """
    cols = list(dict.fromkeys(["platform", "outlet_name", TARGET] + columns + (extra or [])))
    df = data.read("frame", cols, platforms=["facebook", "youtube"], sample=False)
    df = df[df[TARGET].notna()]
    if data.sample and len(df) > data.sample:
        idx = np.random.default_rng(data.cfg.seed).choice(len(df), data.sample, replace=False)
        df = df.iloc[np.sort(idx)]
    df = df.reset_index(drop=True)
    for c in ("platform", "outlet_name"):
        df[c] = df[c].astype(str)
    return df


def month_of(published_at: pd.Series) -> pd.Series:
    return pd.to_datetime(published_at, utc=True).dt.tz_convert(TIMEZONE).dt.strftime("%Y-%m")


def cuts(df: pd.DataFrame, min_rows: int = 500):
    """Разрезите на вариант 1: всички наблюдения и поотделно по платформа."""
    for label, platform in PLATFORM_CUTS:
        part = df if platform is None else df[df["platform"] == platform]
        if len(part) >= min_rows:
            yield label, part


TEST_SIZE = 0.25


def temporal_split(part: pd.DataFrame, features: list[str]):
    """Времево разделяне и запълване на липсващите стойности, както във вариант 1.

    Редовете се подреждат по момент на публикуване (устойчиво сортиране); първите
    75 % са за обучение, последните 25 % – за проверка. Липсващите стойности се
    запълват с медианата от обучаващата част. Признак без нито една стойност в
    разреза или в обучаващата част отпада.
    """
    part = part.reset_index(drop=True)
    features = [c for c in features if part[c].notna().any()]
    order = np.argsort(part["published_at"].to_numpy(), kind="stable")
    cut = int(len(part) * (1 - TEST_SIZE))
    train_idx, test_idx = order[:cut], order[cut:]
    X = part[features].astype(float)
    Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
    features = [c for c in features if Xtr[c].notna().any()]
    med = Xtr[features].median()
    Xtr, Xte = Xtr[features].fillna(med), Xte[features].fillna(med)
    y = part[TARGET].to_numpy(float)
    return Xtr, y[train_idx], Xte, y[test_idx], train_idx, test_idx, features


def test_scores(fit, Xte: pd.DataFrame, yte: np.ndarray) -> dict:
    """Оценка върху периода за проверка: R², средна абсолютна грешка, корелация."""
    pred = fit.predict(Xte) if fit.k else np.full(len(yte), fit.intercept)
    r2 = float(1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2))
    out = {"R² (тест)": r2, "MAE": float(np.mean(np.abs(yte - pred))), "r (прогноза ↔ наблюдавано)": np.nan}
    if fit.k and np.std(pred) > 1e-12:
        out["r (прогноза ↔ наблюдавано)"] = float(np.corrcoef(pred, yte)[0, 1])
    return out


def rank_correlation(fit, Xte: pd.DataFrame, yte: np.ndarray) -> float:
    """Корелация между ранговете на прогнозата и на наблюдаваното (Spearman ρ) – само за проверките."""
    from scipy.stats import rankdata
    if not fit.k:
        return float("nan")
    pred = fit.predict(Xte)
    return float(np.corrcoef(rankdata(pred), rankdata(yte))[0, 1]) if np.std(pred) > 1e-12 else float("nan")


def demean_two_way(table: pd.DataFrame, first, second, tolerance: float = 1e-9, max_iterations: int = 50):
    """Отклонения от средните на две невложени групи (например медия и тема).

    Изважда се средната по първата група, после по втората, и така до сходимост –
    както `demean_two_way` във вариант 1. Резултатът е същият като при множествена
    регресия с фиктивни променливи за двете групи. Връща отклоненията и броя на
    погълнатите степени на свобода (групи в първата − 1 плюс групи във втората − 1).
    """
    a = np.asarray(first)
    b = np.asarray(pd.Series(second).astype(str))
    data = table.astype(float)
    for _ in range(max_iterations):
        before = data.to_numpy(copy=True)
        data = data - data.groupby(a).transform("mean")
        data = data - data.groupby(b).transform("mean")
        if np.nanmax(np.abs(data.to_numpy() - before)) < tolerance:
            break
    absorbed = (pd.Series(a).nunique() - 1) + (pd.Series(b).nunique() - 1)
    return data, int(absorbed)
