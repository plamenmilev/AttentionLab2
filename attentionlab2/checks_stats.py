"""Методи извън списъка на познатите методи – само за проверките (--checks).

Тук са оценките с AR(1) грешки (Prais-Winsten и точната максимална
правдоподобност), добавени след пилота, за да се обясни разликата в значимостта
на трендовете спрямо вариант 1. Те не са методи на вариант 2 и резултатите им
не се цитират като негови; записват се в outputs\\...\\проверки.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .stats import _clean, durbin_watson, linear_trend, regression


def prais_winsten(y, t=None, tol: float = 1e-8, max_iter: int = 100) -> dict:
    """Линеен тренд с AR(1) грешки, итеративна оценка на Prais-Winsten (Autoregression в SPSS).

    Грешките следват e_t = ρ·e_{t−1} + u_t. На всяка итерация ρ се оценява от
    остатъците (наклон на e_t върху e_{t−1}), редът се преобразува
    (y*_1 = √(1−ρ²)·y_1, y*_t = y_t − ρ·y_{t−1}; същото за константата и времето)
    и трендът се оценява отново, докато ρ спре да се променя. За разлика от
    Cochrane-Orcutt първото наблюдение се запазва. Степените на свобода са
    n − 3 (константа, наклон и ρ).
    """
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y), dtype=float) if t is None else np.asarray(t, dtype=float)
    t, y = _clean(t, y)
    n = len(y)
    if n < 6 or np.std(y) == 0:
        return {"n": n, "slope": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "rho": np.nan,
                "dw": np.nan, "iterations": 0, "converged": False}
    X = np.column_stack([np.ones(n), t])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rho, converged, it = 0.0, False, 0
    for it in range(1, max_iter + 1):
        e = y - X @ beta
        new = float(np.clip(np.dot(e[1:], e[:-1]) / np.dot(e[:-1], e[:-1]), -0.999, 0.999))
        c = np.sqrt(1.0 - new ** 2)
        ys = np.r_[c * y[0], y[1:] - new * y[:-1]]
        Xs = np.vstack([c * X[0], X[1:] - new * X[:-1]])
        beta = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        done = abs(new - rho) < tol
        rho = new
        if done:
            converged = True
            break
    u = ys - Xs @ beta
    df = n - 3
    sigma2 = float(u @ u) / df
    cov = sigma2 * np.linalg.inv(Xs.T @ Xs)
    se = float(np.sqrt(cov[1, 1]))
    tval = float(beta[1] / se)
    return {"n": n, "slope": float(beta[1]), "intercept": float(beta[0]), "se": se, "t": tval,
            "p": float(2 * sps.t.sf(abs(tval), df)), "df": df, "rho": rho, "dw": durbin_watson(u),
            "iterations": it, "converged": converged}


def ar1_trend_ml(y) -> dict:
    """Линеен тренд с AR(1) грешки, точна максимална правдоподобност (ARIMA(1,0,0) с тренд, както в SPSS).

    Служи за сверка на prais_winsten; p-стойността е по нормалното разпределение.
    """
    import warnings
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 6 or np.std(y) == 0:
        return {"n": n, "slope": np.nan, "p": np.nan, "rho": np.nan}
    X = np.column_stack([np.ones(n), np.arange(n, dtype=float)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = SARIMAX(y, exog=X, order=(1, 0, 0)).fit(disp=False)
    return {"n": n, "slope": float(f.params[1]), "p": float(f.pvalues[1]), "rho": float(f.params[2])}


# ----------------------------------------------------------------------------
# Индексен метод: разлагане на изменението на средна величина
# ----------------------------------------------------------------------------
def index_decomposition(x0, d0, x1, d1) -> dict:
    """Разлага изменението на общата средна между базисен (0) и текущ (1) период.

    x – средното равнище на всяка единица (медия), d – делът ѝ в обема (Σd = 1).
    Понеже индексите на конструктите са стандартизирани величини около нулата,
    се използват абсолютните размери на изменението, а не отношенията:

        изменение при променлив състав   Δ = Σx₁d₁ − Σx₀d₀
        при постоянен състав             Δx = Σx₁d₁ − Σx₀d₁   (равнищата се променят, структурата е текущата)
        от структурните промени          Δd = Σx₀d₁ − Σx₀d₀   (структурата се променя, равнищата са базисните)

    Δ = Δx + Δd точно. Това са разликите между числителя и знаменателя на индекса
    с променлив състав, на индекса с постоянен състав и на индекса на структурните промени.
    """
    x0, d0, x1, d1 = (np.asarray(a, dtype=float) for a in (x0, d0, x1, d1))
    total = float(np.sum(x1 * d1) - np.sum(x0 * d0))
    fixed = float(np.sum(x1 * d1) - np.sum(x0 * d1))
    struct = float(np.sum(x0 * d1) - np.sum(x0 * d0))
    return {"общо": total, "постоянен състав": fixed, "структурни промени": struct,
            "средна базисен": float(np.sum(x0 * d0)), "средна текущ": float(np.sum(x1 * d1)),
            "условна средна (x₀d₁)": float(np.sum(x0 * d1))}
