"""S1 – Описателен профил и валидност на признаците.

Извадка и дефиниции: `s01_descriptive.py` на вариант 1 (platform = всички, group_by = platform,
top_features = 20, run_tests).
  * цялата аналитична таблица (трите платформи), 56-те годни признака със стойностите им
    такива, каквито са (липсващите остават липсващи; корелациите са по наличните двойки);
    таблицата се чете на порции и корелациите се получават от натрупаните суми, за да не
    се зарежда цялата в паметта – резултатът е същият като при изчисление наведнъж;
  * групите признаци са тези на вариант 1 (формат, шестте текстови групи, двете времеви, образ);
  * разграничимост: средната абсолютна корелация между признаците вътре в групата срещу
    средната им абсолютна корелация с признаците извън нея; групата е разграничима, ако
    първата надвишава втората с повече от 0,1; група от взаимно изключващи се двоични
    признаци не се оценява;
  * силно припокриващи се признаци: двойки с абсолютна корелация над 0,9 сред двайсетте
    признака с най-голямо стандартно отклонение.
Метод: описателни статистики по платформа; корелационна матрица с r на Pearson;
Mann-Whitney U с δ = 2U₁/(n₁n₂) − 1 за ангажираността между платформите.
Във вариант 1: Spearman ρ за корелациите; Cliff's δ с пермутационен тест.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .. import stats
from ..base import Experiment, Result, register
from ..features import (FORMAT_FEATURES, IMAGE_FEATURE_GROUPS, TEMPORAL_FEATURE_GROUPS, TEXT_FEATURE_GROUPS,
                        feature_columns)

FEATURE_GROUPS = {
    "формат · публикация": FORMAT_FEATURES,
    **{f"текст · {k}": v for k, v in TEXT_FEATURE_GROUPS.items()},
    **{f"време · {k}": v for k, v in TEMPORAL_FEATURE_GROUPS.items()},
    **{f"образ · {k}": v for k, v in IMAGE_FEATURE_GROUPS.items()},
}
TOP_FEATURES, MARGIN, REDUNDANT = 20, 0.1, 0.9
BATCH = 250_000


def discriminant_validity(corr: pd.DataFrame, one_of_many: dict[str, bool]) -> pd.DataFrame:
    absolute = corr.abs()
    rows = []
    for name, columns in FEATURE_GROUPS.items():
        inside = [c for c in columns if c in absolute.columns]
        if len(inside) < 2:
            continue
        outside = [c for c in absolute.columns if c not in inside]
        within = absolute.loc[inside, inside].to_numpy()
        within_mean = float(np.nanmean(within[np.triu_indices_from(within, k=1)]))
        between_mean = float(np.nanmean(absolute.loc[inside, outside].to_numpy())) if outside else np.nan
        rows.append({"конструкт": name, "признаци": len(inside), "вътре в конструкта": within_mean,
                     "спрямо други": between_mean, "разлика": within_mean - between_mean,
                     "разграничим": "не се оценява" if one_of_many.get(name, False)
                     else bool(within_mean > between_mean + MARGIN)})
    return pd.DataFrame(rows)


def batches(data, columns: list[str], total: int):
    """Таблицата на порции (за да не се зарежда цялата в паметта); при проба – случайна част от всяка порция."""
    rng = np.random.default_rng(data.cfg.seed)
    share = min(1.0, data.sample / total) if data.sample else 1.0
    for batch in pq.ParquetFile(data.path("frame")).iter_batches(batch_size=BATCH, columns=columns):
        part = batch.to_pandas()
        if share < 1.0:
            part = part[rng.random(len(part)) < share]
        if len(part):
            yield part


@register
class Descriptive(Experiment):
    id = "S1"
    title = "Описателен профил и валидност на признаците"
    question = ("Мерят ли групите признаци различни неща – корелират ли признаците вътре в една група по-силно, "
                "отколкото с признаците извън нея, и кои признаци се припокриват?")
    method = ("Описателни статистики по платформа; корелационна матрица (r на Pearson); Mann-Whitney U за "
              "ангажираността между платформите")
    v1_method = "Описателни статистики; корелационна матрица (Spearman ρ); Cliff's δ с пермутационен тест"
    v1_module = "attentionlab/experiments/s01_descriptive.py"

    def run(self, data, **params) -> Result:
        res = Result()
        usable, _ = feature_columns(data.path("frame"))
        k = len(usable)
        total = data.rows("frame")
        groups = {name: [usable.index(c) for c in cols if c in usable] for name, cols in FEATURE_GROUPS.items()}
        groups = {name: idx for name, idx in groups.items() if idx}

        # ---- първо преминаване: моменти за корелациите (по наличните двойки) и за стандартизацията ----
        N, Sx, Sxx, Sxy = (np.zeros((k, k)) for _ in range(4))
        binary = np.ones(k, dtype=bool)
        exclusive = {name: True for name in groups}
        platform_parts, target_parts, outlets = [], [], set()
        for part in batches(data, ["platform", "outlet_name", "y_log_engagement"] + usable, total):
            X = part[usable].to_numpy(dtype=float)
            M = np.isfinite(X)
            X0 = np.where(M, X, 0.0)
            Mf = M.astype(float)
            N += Mf.T @ Mf
            Sx += X0.T @ Mf
            Sxx += (X0 * X0).T @ Mf
            Sxy += X0.T @ X0
            binary &= np.all(~M | (X == 0.0) | (X == 1.0), axis=0)
            for name, idx in groups.items():
                exclusive[name] = exclusive[name] and bool((X0[:, idx].sum(axis=1) <= 1.0001).all())
            platform_parts.append(part["platform"].astype(str).to_numpy())
            target_parts.append(part["y_log_engagement"].to_numpy(dtype=float))
            outlets.update(part["outlet_name"].astype(str).unique())
        platform, target = np.concatenate(platform_parts), np.concatenate(target_parts)
        n_rows = len(platform)
        n = np.diag(N)
        mean = np.diag(Sx) / n
        std = np.sqrt((np.diag(Sxx) - n * mean ** 2) / (n - 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = Sxy - Sx * Sx.T / N
            var = Sxx - Sx ** 2 / N
            r = cov / np.sqrt(var * var.T)
        r[np.diag_indices(k)] = 1.0
        corr = pd.DataFrame(r, index=usable, columns=usable)
        one_of_many = {name: bool(binary[idx].all() and exclusive[name]) for name, idx in groups.items()}

        # ---- ангажираност по платформи ----
        frame = pd.DataFrame({"platform": platform, "y_log_engagement": target})
        summary = frame.groupby("platform")["y_log_engagement"].agg(["count", "mean", "median", "std"]).reset_index()
        summary.columns = ["platform", "брой", "средно", "медиана", "ст. откл."]
        res.table("Ангажираност по групи", summary)

        # ---- второ преминаване: профил на конструктите по платформи ----
        safe_std = np.where(std > 0, std, np.nan)
        sums, counts = {}, {}
        for part in batches(data, ["platform"] + usable, total):
            Z = (part[usable].to_numpy(dtype=float) - mean) / safe_std
            p = part["platform"].astype(str).to_numpy()
            for name, idx in groups.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)      # ред без нито една стойност в групата
                    score = np.nanmean(Z[:, idx], axis=1)
                for value in np.unique(p):
                    sel = score[p == value]
                    sel = sel[np.isfinite(sel)]
                    sums[(value, name)] = sums.get((value, name), 0.0) + float(sel.sum())
                    counts[(value, name)] = counts.get((value, name), 0) + len(sel)
        profile = pd.DataFrame([{"platform": value, **{name: (sums[(value, name)] / counts[(value, name)]
                                                                 if counts.get((value, name)) else np.nan) for name in groups}}
                                for value in sorted(set(platform))])
        res.table("Профил на конструктите (z-стойности)", profile)

        # ---- разграничимост и припокриване ----
        disc = discriminant_validity(corr, one_of_many)
        res.table("Разграничимост на конструктите", disc)
        top = list(pd.Series(std, index=usable).sort_values(ascending=False).head(TOP_FEATURES).index)
        pairs = [{"признак A": a, "признак B": b, "r": float(corr.loc[a, b])}
                 for i, a in enumerate(top) for b in top[i + 1:]
                 if pd.notna(corr.loc[a, b]) and abs(corr.loc[a, b]) > REDUNDANT]
        res.table("Силно припокриващи се признаци (|r| > 0.9)",
                  pd.DataFrame(pairs, columns=["признак A", "признак B", "r"]))
        res.table("Корелации между най-променливите признаци", corr.loc[top, top].reset_index(names="признак"))

        # ---- ангажираността между платформите ----
        with_target = frame.dropna(subset=["y_log_engagement"])
        groups = sorted(with_target["platform"].unique())
        if len(groups) == 2:
            a = with_target.loc[with_target["platform"] == groups[0], "y_log_engagement"]
            b = with_target.loc[with_target["platform"] == groups[1], "y_log_engagement"]
            mw = stats.mann_whitney(a, b, labels=(groups[0], groups[1]))
            res.table("Сравнение между групите: Ranks", mw["Ranks"])
            res.table("Сравнение между групите: Test Statistics", mw["Test Statistics"])
            res.metric(f"δ ({groups[0]} − {groups[1]})", mw["delta"])
            res.metric(f"δ ({groups[0]} − {groups[1]}): Sig.", mw["p"])
            res.metric(f"разлика в средните ({groups[0]} − {groups[1]})", float(a.mean() - b.mean()))

        evaluated = disc[disc["разграничим"] != "не се оценява"]
        res.metric("брой наблюдения", float(n_rows))
        res.metric("брой признаци", float(k))
        res.metric("брой източници", float(len(outlets)))
        res.metric("средна вътрешноконструктна корелация", float(disc["вътре в конструкта"].mean()))
        res.metric("оценени групи признаци", float(len(evaluated)))
        res.metric("разграничими групи признаци", float((evaluated["разграничим"] == True).sum()))  # noqa: E712
        res.metric("неразграничими групи", ", ".join(evaluated.loc[evaluated["разграничим"] == False, "конструкт"]) or "няма")  # noqa: E712
        res.metric("силно припокриващи се двойки признаци", float(len(pairs)))

        if data.sample:
            res.note(f"ПРОБА: случайна извадка от {n_rows} реда; числата не се цитират.")
        res.note("Корелациите са r на Pearson по наличните двойки стойности: признаците за образа съществуват само за "
                 "YouTube, а тези за формата – само за Facebook. Във вариант 1 същата проверка е със Spearman ρ; двете "
                 "мерки не са едно и също число и се сравняват по извода за всяка група.")
        res.note(f"Група е разграничима, ако средната абсолютна корелация вътре в нея надвишава тази с признаците извън "
                 f"нея с повече от {MARGIN} – прагът на вариант 1. Групата на формата е от взаимно изключващи се двоични "
                 "признаци и не се оценява.")
        res.note("Неразграничима група не значи безполезни признаци, а че групата е сбор от разнородни сигнали; "
                 "твърденията за такава група се правят заедно със състава ѝ.")
        return res
