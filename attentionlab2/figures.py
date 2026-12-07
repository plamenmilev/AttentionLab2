"""Фигурите на вариант 2, съставени от готовите таблици на пълното пускане.

    python run_experiments.py --figures

Модулът не изчислява нищо ново: чете таблиците и метриките от `outputs\\вариант2`
(и двете пренесени таблици на F1 от `data\\еталон`) и ги рисува в оформлението на
съответните фигури в труда. Затова се пуска след експериментите. Рисуват се само
фигурите, чиито числа се сменят спрямо вариант 1:

    Фигура 2.8   S1       корелация вътре в групите признаци и спрямо останалите
    Фигура 2.11  S9       пример за разлагане: обща, поведенческа и съставова крива
    Фигура 4.1   C1       дисонанс и внимание: общо, по подгрупи и вътре в оператора
    Фигура 4.2   E1, E2   обяснена вариация по разрези и принос по модалности
    Фигура 4.3   E3       оценените криви „натоварване → внимание“ по платформи
    Фигура 4.4   E4       седемнайсетте сигнала в двете платформи
    Фигура 4.5   E7       обем и конверсия по оператори
    Фигура П10.1 E3, E4   основният корпус срещу независимия източник (F1, пренесен)

Във фигурите няма доверителни интервали, защото вариант 2 не изчислява такива.
Всеки файл носи представката `В2_`; описът `В2_фигури.md` казва от коя таблица
идва всяко число.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import VARIANT
from .config import Config

# ---- оформлението на фигурите в труда ----
ACC, INK, GRAY, MID, BAND, RED, GRID = "#8a5a00", "#1a1a1a", "#6b6b6b", "#9a9a9a", "#efeeea", "#b02a2a", "#e4e4e4"
DPI = 205
FOLDER = "фигури"

S1_LABELS = {
    "време · competition": "време · конкуренция", "текст · въпросна рамка": "текст · въпросна рамка",
    "текст · load": "текст · натоварване", "образ · perceptual": "образ · перцептивни",
    "текст · affect": "текст · афект", "време · circadian": "време · денонощен цикъл",
    "текст · salience": "текст · забележимост", "текст · difficulty": "текст · трудност",
    "текст · подмамване": "текст · подмамване",
}
SIGNALS = {
    "t_question_word": "Въпросна дума", "t_has_question": "Наличие на въпрос", "t_negation": "Отрицание",
    "t_abs_valence": "Абсолютна валентност", "t_positive": "Положителна лексика", "t_negative": "Отрицателна лексика",
    "t_curiosity_index": "Индекс на любопитството", "t_imperative": "Повелително наклонение",
    "t_deictic": "Указателни думи", "t_arousal": "Възбуда", "t_has_number": "Наличие на число",
    "t_superlative": "Превъзходна степен", "t_valence": "Валентност (нето)", "t_intensifier": "Усилващи наречия",
    "t_second_person": "Второ лице", "t_ellipsis": "Многоточие", "t_curiosity_lexicon": "Лексика на любопитството",
}
LABEL_THRESHOLD = 0.03      # Фигура 4.4: надписват се сигналите с |r| над този праг поне в една платформа и тези, които обръщат знака


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.labelcolor": INK, "savefig.facecolor": "white"})
    return plt


def _num(v: float, digits: int = 3, sign: bool = False) -> str:
    s = f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"
    return s.replace("-", "−")


def _int(v) -> str:
    return f"{int(round(float(v))):,}".replace(",", " ")


def _clean(ax, grid: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


class Source:
    """Четене на таблиците и метриките на пълното пускане; помни какво е прочетено."""

    def __init__(self, cfg: Config, sample: bool = False):
        self.cfg = cfg
        self.out = cfg.output_dir(sample)
        self.used: list[str] = []
        path = self.out / "метрики.csv"
        m = pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame(
            columns=["експеримент", "метрика", "стойност", "режим"])
        self.metrics = {(r["експеримент"], r["метрика"]): r["стойност"] for _, r in m.iterrows()}
        self.modes = sorted(set(m["режим"].astype(str))) if len(m) else []

    def table(self, exp: str, name: str) -> pd.DataFrame:
        path = self.out / "таблици" / exp / name
        if not path.exists():
            raise FileNotFoundError(f"липсва таблицата {exp}\\{name}")
        self.used.append(f"таблици\\{exp}\\{name}")
        return pd.read_csv(path, encoding="utf-8-sig")

    def reference(self, exp: str, name: str) -> pd.DataFrame:
        path = self.cfg.reference_dir / "таблици" / exp / name
        if not path.exists():
            raise FileNotFoundError(f"липсва таблицата на вариант 1 {exp}\\{name}")
        self.used.append(f"data\\еталон\\таблици\\{exp}\\{name} (вариант 1, пренесена)")
        return pd.read_csv(path, encoding="utf-8-sig")

    def metric(self, exp: str, name: str) -> float:
        if (exp, name) not in self.metrics:
            raise KeyError(f"липсва метриката {exp}: {name}")
        self.used.append(f"метрики.csv: {exp} · {name}")
        return float(self.metrics[(exp, name)])


# ----------------------------------------------------------------------------
# Фигура 2.8 – S1
# ----------------------------------------------------------------------------
def figure_2_8(src: Source, path: Path) -> list[str]:
    plt = _plt()
    t = src.table("S1", "В2_S1_Разграничимост_на_конструктите.csv")
    t = t[t["разграничим"].astype(str) != "не се оценява"].copy()
    t["ok"] = t["разграничим"].astype(str) == "True"
    t = t.sort_values("вътре в конструкта", ascending=True).reset_index(drop=True)
    mean_within = src.metric("S1", "средна вътрешноконструктна корелация")
    features = src.metric("S1", "брой признаци")

    fig = plt.figure(figsize=(9.5, 6.6), dpi=DPI)
    ax = fig.add_axes([0.20, 0.10, 0.77, 0.85])
    for y, r in t.iterrows():
        color = ACC if r["ok"] else RED
        ax.plot([r["спрямо други"], r["вътре в конструкта"]], [y, y], color=color, lw=2.2, zorder=2, solid_capstyle="round")
        ax.scatter([r["спрямо други"]], [y], s=42, facecolor="white", edgecolor="#555555", lw=1.6, zorder=3)
        ax.scatter([r["вътре в конструкта"]], [y], s=58, color=color, zorder=3)
        ax.text(r["спрямо други"] - 0.012, y + 0.02, _num(r["спрямо други"]), ha="right", va="center", fontsize=8, color=GRAY)
        ax.text(r["вътре в конструкта"] + 0.012, y + 0.02, _num(r["вътре в конструкта"]), ha="left", va="center",
                fontsize=8.6, fontweight="bold", color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        if not r["ok"]:
            # вдясно от числото, но никога върху пунктира на средната
            ax.text(max(r["вътре в конструкта"] + 0.075, mean_within + 0.012), y + 0.02, "под критерия", ha="left",
                    va="center", fontsize=8, color=RED, style="italic")
    ax.axvline(mean_within, color="#555555", lw=1.1, ls=(0, (3, 3)), zorder=1)
    ax.text(mean_within + 0.008, len(t) - 0.42,
            f"средна вътрешноконструктна\nкорелация върху {int(features)} признака: {_num(mean_within)}",
            ha="left", va="center", fontsize=7.8, color=GRAY, linespacing=1.3)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([S1_LABELS.get(c, c) for c in t["конструкт"]], fontsize=8.8)
    ax.set_ylim(-0.6, len(t) - 0.1)
    high = float(np.ceil((t["вътре в конструкта"].max() + 0.10) * 20) / 20)    # оста следва данните, без празна половина
    ax.set_xlim(-0.06, high)
    ax.set_xlabel("средна корелация (r на Pearson)", fontsize=9)
    _clean(ax, grid="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.scatter([], [], s=58, color=ACC, label="вътре в конструкта")
    ax.scatter([], [], s=42, facecolor="white", edgecolor="#555555", lw=1.6, label="спрямо други конструкти")
    ax.legend(loc="lower right", frameon=False, fontsize=8.6)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return [f"{S1_LABELS.get(r['конструкт'], r['конструкт'])}: вътре {_num(r['вътре в конструкта'])}, спрямо други "
            f"{_num(r['спрямо други'])}{'' if r['ok'] else ' (под критерия)'}" for _, r in t.iloc[::-1].iterrows()] + [
        f"средна корелация вътре в групите: {_num(mean_within)}"]


# ----------------------------------------------------------------------------
# Фигура 2.11 – S9 (пример за разлагане: негативността в уеб корпуса)
# ----------------------------------------------------------------------------
EXAMPLE_PLATFORM, EXAMPLE_CONSTRUCT, EXAMPLE_YEARS = "web", "негативност", 5


def figure_2_11(src: Source, path: Path) -> list[str]:
    plt = _plt()
    t = src.table("S9", "В2_S9_Разлагане_на_тренда.csv")
    r = t[(t["платформа"] == EXAMPLE_PLATFORM) & (t["конструкт"] == EXAMPLE_CONSTRUCT)]
    if len(r) != 1:
        raise KeyError(f"S9: няма ред за {EXAMPLE_PLATFORM} · {EXAMPLE_CONSTRUCT}")
    r = r.iloc[0]
    total, behaviour, composition = float(r["общ наклон (SD/год)"]), float(r["поведенчески"]), float(r["съставов"])
    p_total = float(r["Sig. (общ)"])
    x = np.array([0.0, float(EXAMPLE_YEARS)])

    fig = plt.figure(figsize=(9.5, 5.4), dpi=DPI)
    ax = fig.add_axes([0.10, 0.16, 0.68, 0.78])
    # ивицата е самата съставова част (от нулата до съставовата линия): в S9 трите наклона се оценяват поотделно
    # и поведенческият + съставовият не дават точно общия, затова ивица между общата и поведенческата би била друго число
    ax.fill_between(x, 0.0, composition * x, color=BAND, zorder=1)
    ax.axhline(0, color="#666666", lw=0.9, zorder=2)
    ax.plot(x, composition * x, color=MID, lw=2.0, ls=(0, (5, 3)), zorder=3)
    ax.plot(x, total * x, color=INK, lw=2.6, zorder=4)
    ax.plot(x, behaviour * x, color=ACC, lw=2.6, zorder=4)
    end = float(EXAMPLE_YEARS)
    ax.text(end + 0.08, behaviour * end, f"поведенческа  {_num(behaviour, 4, True)}", va="center", ha="left", fontsize=8.8,
            color=ACC, fontweight="bold")
    ax.text(end + 0.08, total * end, f"обща  {_num(total, 4, True)}  (p = {_num(p_total, 2)})", va="center", ha="left",
            fontsize=8.8, color=INK)
    ax.text(end + 0.08, composition * end, f"съставова  {_num(composition, 4, True)}", va="center", ha="left", fontsize=8.8,
            color=GRAY)
    ax.text(0.66 * end, 0.62 * composition * 0.66 * end, "разместване на дяловете\nмежду операторите", ha="center",
            va="center", fontsize=8.6, color=GRAY, style="italic")
    ax.set_xlim(0, end)
    ax.set_xticks(range(EXAMPLE_YEARS + 1))
    ax.set_xticklabels([f"07.{2021 + k}" for k in range(EXAMPLE_YEARS)] + [f"06.{2021 + EXAMPLE_YEARS}"], fontsize=8.6)
    low, high = min(0.0, composition * end, total * end, behaviour * end), max(0.0, composition * end, total * end, behaviour * end)
    pad = 0.12 * (high - low)
    ax.set_ylim(low - pad, high + pad)
    ax.yaxis.set_major_formatter(lambda v, _: _num(v, 2))
    ax.set_ylabel("натрупана промяна в негативността, SD", fontsize=9, color=INK)
    _clean(ax, grid="y")
    fig.text(0.10, 0.025, "Уеб корпус. Линиите са построени по оценените наклони от S9 (SD за година), с общо начало в първия месец.\n"
             f"Трите наклона са оценени поотделно и не се събират точно: поведенческият и съставовият дават "
             f"{_num(behaviour + composition, 4, True)}, общият е {_num(total, 4, True)}.",
             ha="left", va="bottom", fontsize=8.0, color=GRAY, style="italic", linespacing=1.4)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return [f"общ наклон {_num(total, 4, True)} SD за година (p = {_num(p_total, 4)})",
            f"поведенчески наклон {_num(behaviour, 4, True)}", f"съставов наклон {_num(composition, 4, True)}",
            f"поведенчески + съставов {_num(behaviour + composition, 4, True)}: трите наклона са оценени поотделно и не се "
            f"събират точно до общия",
            "оцветената ивица е съставовата част, от нулата до съставовата линия",
            f"линиите са наклонът, умножен по {EXAMPLE_YEARS} години, с общо начало в нулата"]


# ----------------------------------------------------------------------------
# Фигура 4.1 – C1
# ----------------------------------------------------------------------------
def figure_4_1(src: Source, path: Path) -> list[str]:
    plt = _plt()
    t = src.table("C1", "В2_C1_Correlations_Δ_и_изчистени_гледания.csv").set_index("подгрупа")
    inside = src.table("C1", "В2_C1_Вътре_в_оператора_идентично_срещу_преформулирано_заглавие.csv")
    rows = [("идентично заглавие", "идентично\nзаглавие", INK), ("преформулирано", "преформулирано\nзаглавие", INK),
            ("всички", "всички двойки", GRAY)]
    fig = plt.figure(figsize=(9.0, 5.5), dpi=DPI)
    ax = fig.add_axes([0.16, 0.11, 0.31, 0.82])
    ax.set_title("Общо и по подгрупи", fontsize=9.6, color=INK, pad=10)
    values = [float(t.loc[k, "r"]) for k, _, _ in rows]
    for i, (key, _, color) in enumerate(rows):
        y = len(rows) - 1 - i
        r, n = float(t.loc[key, "r"]), float(t.loc[key, "N"])
        ax.scatter([r], [y], s=95, color=color, zorder=3)
        ax.text(r, y + 0.25, _num(r), ha="center", va="center", fontsize=9.4, fontweight="bold", color=color)
        ax.text(r, y - 0.27, f"n = {_int(n)}", ha="center", va="center", fontsize=7.8, color=GRAY)
    ax.axvline(0, color=RED, lw=1.2, ls=(0, (3, 2)), zorder=2)
    low = min(-0.14, float(np.floor((min(values) - 0.03) * 100) / 100))
    ax.set_xlim(low, 0.056)
    ax.text(0.005, len(rows) - 0.52, "хипотезата\nза примамка\nизисква r > 0", ha="left", va="center", fontsize=7.8,
            color=RED, style="italic", linespacing=1.25)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab, _ in rows][::-1], fontsize=8.8, color=INK)
    ax.set_ylim(-0.62, len(rows) - 0.38)
    ticks = [x for x in (-0.16, -0.12, -0.08, -0.04, 0.0, 0.04) if x >= low]    # през 0.04 – през 0.03 се сливаха
    ax.set_xticks(ticks)
    ax.set_xticklabels([("0" if abs(x) < 1e-9 else _num(x, 2, sign=x > 0)) for x in ticks])
    ax.set_xlabel("r  ·  дисонанс ↔ внимание", fontsize=9, color=GRAY)
    _clean(ax, grid="x")

    ax2 = fig.add_axes([0.64, 0.11, 0.35, 0.82])
    ax2.set_title("Вътре в отделния оператор", fontsize=9.6, color=INK, pad=10)
    inside = inside.copy()
    inside["по-силно"] = inside["по-силно отрицателна при идентичното"].astype(str).isin(["True", "да"])
    inside["разлика"] = inside["r · преформулирано"] - inside["r · идентично заглавие"]
    inside = pd.concat([inside[inside["по-силно"]].sort_values("r · идентично заглавие"),
                        inside[~inside["по-силно"]].sort_values("r · идентично заглавие")], ignore_index=True)
    k = len(inside)
    for i, r in inside.iterrows():
        y = k - 1 - i
        a, b = float(r["r · идентично заглавие"]), float(r["r · преформулирано"])
        ax2.plot([a, b], [y, y], color="#dcdcdc", lw=3.2, zorder=1, solid_capstyle="round")
        ax2.scatter([a], [y], s=62, color=INK, zorder=3)
        ax2.scatter([b], [y], s=62, color=ACC, zorder=3)
    ax2.axvline(0, color="#666666", lw=0.9, zorder=0)
    ax2.set_yticks(range(k))
    ax2.set_yticklabels(list(inside["медия"])[::-1], fontsize=8.8, color=INK)
    ax2.set_ylim(-1.25, k - 0.45)    # място за легендата под последния ред
    both = pd.concat([inside["r · идентично заглавие"], inside["r · преформулирано"]])
    ax2.set_xlim(min(-0.20, float(both.min()) - 0.03), max(0.075, float(both.max()) + 0.03))
    ax2.set_xlabel("r  ·  дисонанс ↔ внимание", fontsize=9, color=GRAY)
    _clean(ax2, grid="x")
    ax2.scatter([], [], s=62, color=INK, label="идентично заглавие")    # същите думи като в левия панел
    ax2.scatter([], [], s=62, color=ACC, label="преформулирано заглавие")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8.2,
               labelcolor=GRAY)    # бял фон: нулевата линия минава под легендата
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    out = [f"{key}: r = {_num(float(t.loc[key, 'r']), 4)} (n = {_int(t.loc[key, 'N'])})" for key, _, _ in rows]
    out += [f"{r['медия']}: идентично {_num(float(r['r · идентично заглавие']), 4)} (n = {_int(r['N · идентично заглавие'])}); "
            f"преформулирано {_num(float(r['r · преформулирано']), 4)} (n = {_int(r['N · преформулирано'])})"
            for _, r in inside.iterrows()]
    out.append(f"по-силно отрицателна при идентичното заглавие: при {int(inside['по-силно'].sum())} от {k} оператора")
    return out


# ----------------------------------------------------------------------------
# Фигура 4.2 – E1 и E2
# ----------------------------------------------------------------------------
def figure_4_2(src: Source, path: Path) -> list[str]:
    plt = _plt()
    from matplotlib.patches import Patch
    e1 = src.table("E1", "В2_E1_Резултати.csv")

    def r2(cut: str, model: str) -> float:
        row = e1[(e1["разрез"] == cut) & (e1["модел"].astype(str).str.startswith(model))]
        return float(row["R² (тест)"].iloc[0])

    bars = [("видео\nплатформа", r2("youtube", "множествена регресия"), ACC),
            ("обединено", r2("всички", "множествена регресия"), "#6e6e6e"),
            ("социална\nмрежа", r2("facebook", "множествена регресия"), INK),
            ("базова\nлиния", r2("всички", "базова линия"), "#d9d9d9")]
    fig = plt.figure(figsize=(9.5, 5.9), dpi=DPI)
    ax = fig.add_axes([0.09, 0.12, 0.34, 0.78])
    ax.set_title("Множествена регресия", fontsize=9.6, color=INK, pad=10)
    top = max(v for _, v, _ in bars)
    for k, (_, v, c) in enumerate(bars):
        ax.bar(k, v, width=0.62, color=c, zorder=3)
        ax.text(k, max(v, 0) + top * 0.035, _num(v), ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)
    ax.axhline(0, color="#555555", lw=0.8, zorder=4)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.6)
    ax.set_ylim(-top * 0.06, top * 1.18)
    ax.set_ylabel("обяснена вариация (R², период за проверка)", fontsize=9)
    _clean(ax, grid="y")
    ax.tick_params(axis="x", length=0)

    yt = src.table("E2", "В2_E2_Принос_по_модалности_youtube.csv").set_index("модалност")
    fb = src.table("E2", "В2_E2_Принос_по_модалности_facebook.csv").set_index("модалност")
    col = "уникален принос ΔR², тест"
    groups = [("изображение", "изображение"), ("текст", "текст"), ("метаданни/време", "метаданни\nи време"), ("формат", "формат")]
    ax2 = fig.add_axes([0.54, 0.12, 0.44, 0.78])
    ax2.set_title("Принос по модалности, вътре в средата", fontsize=9.6, color=INK, pad=10)
    w = 0.36
    peak = max([float(yt[col].max()), float(fb[col].max())])
    lines = []
    for k, (key, _) in enumerate(groups):
        for table, shift, color, missing in ((yt, -w / 2, ACC, "няма признаци"), (fb, w / 2, INK, "няма изображения")):
            x = k + shift
            if key not in table.index:
                ax2.text(x, peak * 0.03, missing, ha="center", va="bottom", fontsize=7.6, color=GRAY, style="italic", rotation=90)
                continue
            v = float(table.loc[key, col])
            lines.append(f"{key} · {'видео платформа' if color == ACC else 'социална мрежа'}: ΔR² = {_num(v, 4)}")
            if v <= 1e-6:
                ax2.text(x, peak * 0.03, "нула", ha="center", va="bottom", fontsize=7.6, color=GRAY, style="italic", rotation=90)
                continue
            ax2.bar(x, v, width=w, color=color, zorder=3)
            left = shift < 0     # надписът на левия стълб завършва преди средата, на десния започва след нея
            ax2.text(k - 0.02 if left else k + 0.02, v + peak * 0.02, _num(v, 4), ha="right" if left else "left", va="bottom",
                     fontsize=8.2, fontweight="bold", color=color)
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels([g[1] for g in groups], fontsize=8.6)
    ax2.set_ylim(0, peak * 1.26)
    ax2.set_ylabel("уникален принос (ΔR²)", fontsize=9)
    _clean(ax2, grid="y")
    ax2.tick_params(axis="x", length=0)
    ax2.legend(handles=[Patch(color=ACC, label="видео платформа"), Patch(color=INK, label="социална мрежа")],
               loc="upper right", frameon=False, fontsize=8.4)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return [f"{name.replace(chr(10), ' ')}: R² = {_num(v, 4)}" for name, v, _ in bars] + lines


# ----------------------------------------------------------------------------
# Фигура 4.3 – E3 (оценените квадратични криви по платформи)
# ----------------------------------------------------------------------------
E3_SLICES = [("видео платформа", "_youtube", ACC, "-", 2.6), ("социална мрежа", "_facebook", INK, "-", 2.6),
             ("обединено", "", "#666666", (0, (5, 3)), 1.8)]
E3_XLIM = 40.0      # кривите се рисуват между −40 и +40 единици LIX спрямо средното на оператора


def _e3_row(src: Source, suffix: str) -> dict:
    t = src.table("E3", f"В2_E3_Проверка_за_обърнато_U{suffix}.csv").set_index("показател")["стойност"]
    num = lambda k: float(t[k])
    return {"b1": num("β₁ (квадратичен модел)"), "b2": num("β₂"), "vertex": num("връх"), "kind": str(t["вид на върха"]),
            "p5": num("5-и персентил на x"), "p95": num("95-и персентил на x"),
            "below": num("дял на наблюденията под върха"), "above": num("дял на наблюденията над върха")}


def figure_4_3(src: Source, path: Path) -> list[str]:
    plt = _plt()
    rows = {name: _e3_row(src, suffix) for name, suffix, *_ in E3_SLICES}
    x = np.linspace(-E3_XLIM, E3_XLIM, 400)
    curve = lambda r, v: r["b1"] * v + r["b2"] * v * v

    fig = plt.figure(figsize=(9.0, 5.58), dpi=DPI)
    ax = fig.add_axes([0.085, 0.115, 0.895, 0.86])
    pooled = rows["обединено"]
    ax.axvspan(pooled["p5"], pooled["p95"], color="#f6f5f1", zorder=0)
    ax.axhline(0, color="#cfcfcf", lw=0.8, zorder=1)
    for name, _, color, style, width in E3_SLICES:
        ax.plot(x, curve(rows[name], x), color=color, lw=width, ls=style, label=name, zorder=3)
    top = max(float(curve(rows[name], x).max()) for name in rows)
    bottom = min(float(curve(rows[name], x).min()) for name in rows)
    ax.text(0.5 * (pooled["p5"] + pooled["p95"]), top - 0.07 * (top - bottom), "централните 90% от наблюденията",
            ha="center", va="center", fontsize=8.6, color=GRAY, style="italic")
    notes = []
    for name, _, color, *_ in E3_SLICES[:2]:
        r = rows[name]
        word = "дъно" if r["b2"] > 0 else "връх"
        beyond = r["above"] if r["vertex"] > 0 else r["below"]
        inside = abs(r["vertex"]) <= E3_XLIM
        text = f"{word} при {_num(r['vertex'], 1, True)}\n" + (
            f"(отвъд него са {_num(100 * beyond, 1)}% от наблюденията)" if inside else "(извън графиката)")
        if inside:
            ax.plot([r["vertex"]], [curve(r, r["vertex"])], "o", color=color, ms=7, zorder=5)
            ax.annotate(text, (r["vertex"], curve(r, r["vertex"])), xytext=(-74, -50), textcoords="offset points", ha="center",
                        va="center", fontsize=8.4, color=color, arrowprops=dict(arrowstyle="-", color=color, lw=0.9))
        else:
            edge = E3_XLIM if r["vertex"] > 0 else -E3_XLIM
            ax.annotate(text, (edge * 0.95, curve(r, edge * 0.95)), xytext=(-78, 96), textcoords="offset points", ha="center",
                        va="center", fontsize=8.4, color=color, arrowprops=dict(arrowstyle="-", color=color, lw=0.9))
        notes.append(f"{name}: {word} при {_num(r['vertex'], 2, True)}; отвъд него {_num(100 * beyond, 2)}% от наблюденията; "
                     f"β₁ = {_num(r['b1'], 6, True)}; β₂ = {_num(r['b2'], 6, True)}")
    ax.set_xlim(-E3_XLIM - 4, E3_XLIM + 2)
    ax.set_ylim(bottom - 0.36 * (top - bottom), top + 0.05 * (top - bottom))
    ax.xaxis.set_major_formatter(lambda v, _: _num(v, 0))
    ax.yaxis.set_major_formatter(lambda v, _: _num(v, 1))
    ax.set_xlabel("когнитивно натоварване (LIX), отклонение от средното на оператора", fontsize=9, color=GRAY)
    ax.set_ylabel("предсказано внимание (ст. отклонения)", fontsize=9, color=GRAY)
    _clean(ax, grid="y")
    ax.legend(loc="lower left", frameon=False, fontsize=8.8, labelcolor=GRAY, handlelength=2.6)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    r = pooled
    return notes + [f"обединено: връх при {_num(r['vertex'], 2, True)}; β₁ = {_num(r['b1'], 6, True)}; β₂ = {_num(r['b2'], 6, True)}",
                    f"оцветената ивица е между 5-ия и 95-ия персентил на обединената извадка: от {_num(r['p5'], 1, True)} до {_num(r['p95'], 1, True)}",
                    f"кривите са β₁·x + β₂·x² между −{E3_XLIM:.0f} и +{E3_XLIM:.0f} единици LIX, без свободния член"]


# ----------------------------------------------------------------------------
# Фигура 4.4 – E4
# ----------------------------------------------------------------------------
# отместване на надписа спрямо точката (в единиците на осите) и подравняване
LABEL_OFFSETS = {
    "t_question_word": (0.0045, 0.0, "left"), "t_has_question": (0.0, 0.0062, "center"),
    "t_curiosity_index": (0.0045, -0.0005, "left"), "t_imperative": (0.0, 0.0062, "center"),
    "t_positive": (-0.004, 0.0068, "right"), "t_valence": (0.0045, 0.0, "left"),
    "t_negative": (-0.0045, 0.0, "right"), "t_negation": (0.0045, 0.0, "left"),
    "t_superlative": (0.0045, 0.0, "left"), "t_abs_valence": (0.0045, 0.0, "left"),
    "t_curiosity_lexicon": (-0.0045, 0.0, "right"),
}


def figure_4_4(src: Source, path: Path) -> list[str]:
    plt = _plt()
    from matplotlib.patches import Rectangle
    fb = src.table("E4", "В2_E4_Връзка_на_сигналите_с_вниманието_facebook.csv")
    yt = src.table("E4", "В2_E4_Връзка_на_сигналите_с_вниманието_youtube.csv")
    j = fb[["признак", "r", "значимо"]].merge(yt[["признак", "r", "значимо"]], on="признак", suffixes=(" fb", " yt"))
    for c in ("значимо fb", "значимо yt"):
        j[c] = j[c].astype(str).isin(["True", "да"])
    j["обръща"] = (np.sign(j["r fb"]) != np.sign(j["r yt"])) & j["значимо fb"] & j["значимо yt"]
    # надписват се големите и всички, които обръщат знака – иначе червена точка остава без име
    j["надпис"] = (j["r fb"].abs() >= LABEL_THRESHOLD) | (j["r yt"].abs() >= LABEL_THRESHOLD) | j["обръща"]
    lim = float(np.ceil((max(j["r fb"].abs().max(), j["r yt"].abs().max()) + 0.012) * 100) / 100)

    fig = plt.figure(figsize=(9.0, 5.5), dpi=DPI)
    ax = fig.add_axes([0.095, 0.105, 0.89, 0.865])
    ax.add_patch(Rectangle((-lim, 0), lim, lim, fc=BAND, ec="none", zorder=0))
    ax.add_patch(Rectangle((0, -lim), lim, lim, fc=BAND, ec="none", zorder=0))
    ax.plot([-lim, lim], [-lim, lim], color="#dcdcdc", lw=1.4, zorder=1)
    ax.axhline(0, color="#666666", lw=0.9, zorder=1)
    ax.axvline(0, color="#666666", lw=0.9, zorder=1)
    for _, r in j.iterrows():
        big = bool(r["надпис"])
        color = RED if r["обръща"] else (INK if big else "#6b6b6b")
        ax.scatter([r["r fb"]], [r["r yt"]], s=70 if big else 26, color=color, zorder=3)
        if big:
            dx, dy, ha = LABEL_OFFSETS.get(r["признак"], (0.0045, 0.0, "left"))
            ax.text(r["r fb"] + dx, r["r yt"] + dy, SIGNALS.get(r["признак"], r["признак"]), ha=ha, va="center",
                    fontsize=8.2, color=color)
    ax.text(-lim * 0.92, lim * 0.87, "обръщат знака си", ha="left", va="center", fontsize=8.8, color=RED, style="italic")
    ax.text(lim * 0.97, -lim * 0.9, "обръщат знака си", ha="right", va="center", fontsize=8.8, color=RED, style="italic")
    ax.text(lim * 0.97, lim * 0.9, "диагонал:\nеднакви стойности", ha="right", va="center", fontsize=8.2, color=GRAY,
            style="italic", linespacing=1.25)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("r  ·  социална мрежа", fontsize=9, color=GRAY)
    ax.set_ylabel("r  ·  видео платформа", fontsize=9, color=GRAY)
    ax.xaxis.set_major_formatter(lambda v, _: _num(v, 2))
    ax.yaxis.set_major_formatter(lambda v, _: _num(v, 2))
    _clean(ax, grid="both")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    out = [f"{SIGNALS.get(r['признак'], r['признак'])}: социална мрежа {_num(r['r fb'], 4, True)}, видео платформа "
           f"{_num(r['r yt'], 4, True)}{' (надписан)' if r['надпис'] else ''}{' (обръща знака, значим и в двете)' if r['обръща'] else ''}"
           for _, r in j.sort_values("r fb").iterrows()]
    out.append(f"обръщат знака си и са значими и в двете платформи: {int(j['обръща'].sum())} от {len(j)} сигнала")
    return out


# ----------------------------------------------------------------------------
# Фигура 4.5 – E7
# ----------------------------------------------------------------------------
E7_OFFSETS = {    # (dx в точки, dy в точки, подравняване)
    "Bloomberg": (0, -13, "center"), "Блиц": (0, 9, "center"), "Новините на NOVA": (-6, 3, "right"),
    "Bulgaria ON AIR": (-6, 3, "right"), "БНТ Новини": (-6, 3, "right"), "Euronews Bulgaria": (-6, 3, "right"),
    "bTV Новините": (-4, 9, "center"), "БГНЕС": (7, -8, "left"),
}


def figure_4_5(src: Source, path: Path) -> list[str]:
    plt = _plt()
    t = src.table("E7", "В2_E7_Конверсия_по_медия.csv")
    t = t[t["платформа"] == "facebook"]
    b = src.table("E7", "В2_E7_Между_медиите_степенен_модел_и_корелации.csv").set_index("платформа").loc["facebook"]
    fig = plt.figure(figsize=(9.0, 5.5), dpi=DPI)
    ax = fig.add_axes([0.09, 0.105, 0.895, 0.865])
    xs = np.linspace(np.log(t["публикации"].min() * 0.9), np.log(t["публикации"].max() * 1.08), 100)
    ax.plot(np.exp(xs), np.exp(float(b["константа ln b0 (Power)"]) + float(b["еластичност b1 (Power)"]) * xs), color=ACC, lw=2.2, zorder=2)
    ax.scatter(t["публикации"], t["конверсия"], s=62, color=INK, zorder=3)
    for _, r in t.iterrows():
        dx, dy, ha = E7_OFFSETS.get(r["медия"], (7, 3, "left"))
        ax.annotate(r["медия"], (r["публикации"], r["конверсия"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=8.2, color=INK)
    ax.set_xscale("log")
    low_x, high_x = t["публикации"].min() * 0.86, t["публикации"].max() * 1.17
    ticks = [v for v in (500, 800, 1200, 2000, 3000, 5000, 8000, 12000, 20000, 30000, 50000, 80000, 120000) if low_x <= v <= high_x]
    ax.set_xticks(ticks)
    ax.set_xticklabels([_int(v) for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(low_x, high_x)
    ax.set_xlabel("брой публикации за периода (логаритмична скала)", fontsize=9, color=GRAY)
    ax.set_ylabel("конверсия (медиана на ангажираност / показвания)", fontsize=9, color=GRAY)
    low, high = float(b["r след махане на една медия: най-малко"]), float(b["най-много"])
    ax.text(0.86, 0.90, f"r = {_num(float(b['r (ln обем ↔ ln конверсия)']))}   ·   p = {_num(float(b['Sig.']))}   ·   "
                        f"{int(b['медии'])} оператора\nразмах при изключване на един: [{_num(low, 2)}; {_num(high, 2)}]",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.6, color=GRAY, style="italic", linespacing=1.4)
    _clean(ax, grid="both")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return [f"{r['медия']}: {_int(r['публикации'])} публикации; конверсия {_num(float(r['конверсия']), 5)}" for _, r in t.iterrows()] + [
        f"степенен модел: еластичност {_num(float(b['еластичност b1 (Power)']), 4)}; r = {_num(float(b['r (ln обем ↔ ln конверсия)']), 4)}; "
        f"p = {_num(float(b['Sig.']), 4)}; r при изключване на един оператор от {_num(low, 4)} до {_num(high, 4)}"]


# ----------------------------------------------------------------------------
# Фигура П10.1 – основният корпус срещу независимия източник
# ----------------------------------------------------------------------------
def figure_p10_1(src: Source, path: Path) -> list[str]:
    plt = _plt()
    from matplotlib.patches import Patch
    e4 = src.table("E4", "В2_E4_Връзка_на_сигналите_с_вниманието_facebook.csv").set_index("признак")["r"]
    e3 = src.table("E3", "В2_E3_Корелации_с_вниманието_по_признак_facebook.csv").set_index("признак")["r"]
    asym = src.table("E4", "В2_E4_Асиметрия_по_платформи.csv").set_index("платформа")
    f1 = src.reference("F1", "корелации_признак__ангажираност.csv").set_index("признак")["Spearman ρ"]
    f1a = src.reference("F1", "асиметрия_на_негативността.csv")
    f1_asym = float(f1a["ранг-бисериална r"].dropna().iloc[0])
    rows = [("Въпросна дума", float(e4["t_question_word"]), float(f1["f_question_word"])),
            ("Индекс на любопитството", float(e4["t_curiosity_index"]), float(f1["f_curiosity_index"])),
            ("Брой думи", float(e3["t_words"]), float(f1["f_words"])),
            ("Емоционална натовареност", float(e4["t_abs_valence"]), float(f1["f_abs_valence"])),
            ("Асиметрия на негативността*", float(asym.loc["facebook", "δ"]), f1_asym),
            ("Индекс LIX", float(e3["t_lix"]), float(f1["f_lix"]))]
    same = sum(np.sign(a) == np.sign(b) for _, a, b in rows)
    lim = float(np.ceil((max(max(abs(a), abs(b)) for _, a, b in rows) + 0.018) * 100) / 100)
    fig = plt.figure(figsize=(9.0, 5.5), dpi=DPI)
    ax = fig.add_axes([0.25, 0.20, 0.70, 0.77])
    h = 0.34
    k = len(rows)
    for i, (_, a, b) in enumerate(rows):
        y = k - 1 - i
        ax.barh(y + h / 2, a, height=h, color=INK, zorder=3)
        ax.barh(y - h / 2, b, height=h, color=ACC, alpha=0.75, zorder=3)
        for v, yy, c in ((a, y + h / 2, INK), (b, y - h / 2, ACC)):
            ax.text(v + (0.0035 if v >= 0 else -0.0035), yy, _num(v), ha="left" if v >= 0 else "right", va="center",
                    fontsize=8.2, color=c)
    ax.axvline(0, color="#666666", lw=1.0, zorder=4)
    ax.set_yticks(range(k))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9, color=INK)
    ax.set_ylim(-0.75, k - 0.25)
    ax.set_xlim(-lim, lim)
    ax.set_xticks([x for x in np.arange(-0.10, 0.1001, 0.02) if abs(x) <= lim + 1e-9])
    ax.xaxis.set_major_formatter(lambda v, _: _num(v, 2))
    ax.set_xlabel("връзка с вниманието", fontsize=9, color=GRAY)
    ax.text(0.98, 0.96, "всичките шест съвпадат по знак" if same == k == 6 else f"{same} от {k} съвпадат по знак",
            transform=ax.transAxes, ha="right", va="center", fontsize=8.6, color=GRAY, style="italic")
    _clean(ax, grid="x")
    fig.legend(handles=[Patch(color=INK, label="основен корпус: r на Pearson"),
                        Patch(color=ACC, alpha=0.75, label="независим източник: Spearman ρ")],
               loc="lower left", bbox_to_anchor=(0.012, 0.005), frameon=False, fontsize=8.2, ncol=1)
    # асиметрията е една и съща статистика в двата източника (в F1 на вариант 1 се нарича ранг-бисериална r);
    # останалите редове сравняват r с ρ – различни мерки, затова се чете знакът и порядъкът
    fig.text(0.985, 0.03, "r и ρ не са едно и също число: сравняват се знакът и порядъкът\n"
             "* и в двата източника δ = 2U₁/(n₁n₂) − 1 (в F1 – „ранг-бисериална r“)",
             ha="right", va="bottom", fontsize=7.6, color=GRAY, style="italic", linespacing=1.4)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return [f"{name}: основен корпус {'δ' if name.endswith('*') else 'r'} {_num(a, 4, True)}; независим източник "
            f"{'δ' if name.endswith('*') else 'ρ'} {_num(b, 4, True)}" for name, a, b in rows] + [
        f"съвпадат по знак: {same} от {k}",
        "r и ρ не са едно и също число; при асиметрията и двата източника дават δ = 2U₁/(n₁n₂) − 1 "
        "(в F1 на вариант 1 се нарича ранг-бисериална r)"]


FIGURES = [
    ("Фигура 2.8", "В2_Фигура_2_8_разграничимост.png", "Корелация вътре в групите признаци и спрямо останалите (S1)", figure_2_8),
    ("Фигура 2.11", "В2_Фигура_2_11_пример_за_разлагане.png", "Пример за разлагане: обща, поведенческа и съставова крива (S9)", figure_2_11),
    ("Фигура 4.1", "В2_Фигура_4_1_дисонанс_и_внимание.png", "Дисонанс и внимание по подгрупи и вътре в оператора (C1)", figure_4_1),
    ("Фигура 4.2", "В2_Фигура_4_2_обяснена_вариация.png", "Обяснена вариация по разрези и принос по модалности (E1, E2)", figure_4_2),
    ("Фигура 4.3", "В2_Фигура_4_3_натоварване_и_внимание.png", "Оценени криви „натоварване → внимание“ по платформи (E3)", figure_4_3),
    ("Фигура 4.4", "В2_Фигура_4_4_седемнайсетте_сигнала.png", "Седемнайсетте сигнала: социална мрежа срещу видео платформа (E4)", figure_4_4),
    ("Фигура 4.5", "В2_Фигура_4_5_обем_и_конверсия.png", "Обем на производството и конверсия по оператори (E7)", figure_4_5),
    ("Фигура П10.1", "В2_Фигура_П10_1_независим_източник.png", "Основният корпус срещу независимия източник (E3, E4; F1 пренесен)", figure_p10_1),
]


def build_figures(cfg: Config, sample: bool = False) -> Path:
    """Рисува фигурите от наличните таблици и записва описа им. Връща пътя до описа."""
    src = Source(cfg, sample)
    folder = src.out / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    label = "ПРОБА върху извадка – фигурите не се използват" if sample else "пълно пускане"
    md = [f"# {VARIANT} · фигури ({label})", "",
          "Съставени от готовите таблици на вариант 2; нови изчисления няма. Във фигурите няма доверителни интервали.", "",
          f"Съставени на: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}  ",
          f"Режим на метриките: {', '.join(src.modes) or 'няма'}", ""]
    for number, filename, title, draw in FIGURES:
        src.used = []
        md += [f"## {number}. {title}", ""]
        try:
            values = draw(src, folder / filename)
        except (FileNotFoundError, KeyError) as error:
            md += [f"НЕ Е СЪСТАВЕНА: {error}.", ""]
            print(f"[фигури] {number}: не е съставена – {error}")
            continue
        md += [f"Файл: `{FOLDER}\\{filename}`  ", "Източници: " + "; ".join(f"`{u}`" for u in dict.fromkeys(src.used)), "",
               "Стойности във фигурата:", ""] + [f"- {v}" for v in values] + [""]
        print(f"[фигури] {number}: {filename}")
    path = folder / "В2_фигури.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
