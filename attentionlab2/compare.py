"""Сравнителна таблица „извод – вариант 1 – вариант 2 – съвпада ли“ (етап 3).

Лявата страна е от замразената батерия на вариант 1 (копието в data\\еталон:
`метрики.csv` и таблиците). Дясната страна е от `метрики.csv` и таблиците на
вариант 2. Числата на вариант 1 само се четат.

Оценката се поставя по предварително записано правило, а не на око:
  * посока    – знакът на двете величини (или коя страна на прага); когато изводът
                стъпва на няколко реда – знаците съвпадат при поне 80 % от тях;
  * величина  – „близка“, ако разликата е в рамките на посочения за реда допуск;
  * значимост – сравнява се само където и двата варианта дават тест;
  * оценка    – „съвпада“ (посока, величина и значимост), „съвпада по посока“
                (посоката е същата, величината или значимостта се различават),
                „не съвпада“ (посоката е различна), „пренесено“ (величината
                е взета от вариант 1 без нов метод).

    python run_experiments.py --compare
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import VARIANT
from .config import Config
from .report import _slug, to_markdown


# ----------------------------------------------------------------------------
class Sources:
    def __init__(self, cfg: Config, sample: bool):
        self.cfg = cfg
        self.out = cfg.output_dir(sample)
        self.ref = cfg.reference_dir
        m1 = pd.read_csv(self.ref / "метрики.csv", encoding="utf-8-sig")
        self.v1 = {(r["експеримент"], r["метрика"]): r["стойност"] for _, r in m1.iterrows()}
        path2 = self.out / "метрики.csv"
        m2 = pd.read_csv(path2, encoding="utf-8-sig") if path2.exists() else pd.DataFrame(
            columns=["експеримент", "метрика", "стойност", "режим"])
        self.v2 = {(r["експеримент"], r["метрика"]): r["стойност"] for _, r in m2.iterrows()}
        self.modes = sorted(set(m2["режим"])) if len(m2) else []

    def m1(self, exp, metric):
        return _num(self.v1.get((exp, metric)))

    def m2(self, exp, metric):
        return _num(self.v2.get((exp, metric)))

    def s2(self, exp, metric):
        v = self.v2.get((exp, metric))
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)

    def t1(self, folder, name) -> pd.DataFrame | None:
        p = self.ref / "таблици" / folder / name
        return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None

    def t2(self, exp, name) -> pd.DataFrame | None:
        p = self.out / "таблици" / exp / name
        return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None


class CheckSources(Sources):
    """Основните резултати плюс проверките (outputs\\...\\проверки) – само за бележките от проверките."""

    def __init__(self, cfg: Config, sample: bool):
        super().__init__(cfg, sample)
        self.checks_dir = self.out / "проверки"
        path = self.checks_dir / "метрики_проверки.csv"
        self.available = path.exists()
        if self.available:
            m = pd.read_csv(path, encoding="utf-8-sig")
            self.v2 = {**self.v2, **{(r["експеримент"], r["метрика"]): r["стойност"] for _, r in m.iterrows()}}

    def t2(self, exp, name) -> pd.DataFrame | None:
        base = super().t2(exp, name)
        if base is not None:
            return base
        p = self.checks_dir / "таблици" / exp / name
        return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _f(v, digits=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "няма"
    if isinstance(v, str):
        return v
    if float(v) == int(v) and abs(v) < 1e12:
        return f"{int(v)}"
    if abs(v) < 1e-3:
        return f"{v:.3g}"
    return f"{v:.{digits}f}"


def _same_sign(a, b):
    if not (np.isfinite(a) and np.isfinite(b)):
        return None
    return bool(np.sign(a) == np.sign(b))


def _close(a, b, rel=0.10, abs_=0.0):
    if not (np.isfinite(a) and np.isfinite(b)):
        return None
    return bool(abs(a - b) <= max(abs_, rel * max(abs(a), abs(b))))


def _verdict(direction, magnitude, significance, carried=False):
    if carried:
        return "пренесено"
    if direction is None:
        return "няма данни от вариант 2"
    if direction is False:
        return "не съвпада"
    if magnitude is False or significance is False:
        return "съвпада по посока"
    return "съвпада"


def _yn(v, yes, no):
    return "неприложимо" if v is None else (yes if v else no)


def _row(finding, exp, m1, v1, m2, v2, direction, magnitude, significance, note="", carried=False, check_note=""):
    return {"извод": finding, "експеримент": exp, "метод във вариант 1": m1, "стойност във вариант 1": v1,
            "метод във вариант 2": m2, "стойност във вариант 2": v2,
            "посока": _yn(direction, "същата", "различна"),
            "величина на ефекта": _yn(magnitude, "близка", "различна"),
            "значимост": _yn(significance, "същата", "различна"),
            "оценка": _verdict(direction, magnitude, significance, carried), "бележка": note.strip(),
            CHECK_COLUMN: (check_note or "").strip()}


CHECK_COLUMN = "бележка от проверките (не се цитира)"


def _cn(chk, helper, *args) -> str:
    """Бележка от проверките; празна, когато проверките не са пускани или таблицата им липсва."""
    if chk is None:
        return ""
    try:
        return helper(chk, *args)
    except (KeyError, IndexError, ValueError, TypeError, AttributeError):
        return ""


CUTS = [("", "всички"), (" · facebook", "Facebook"), (" · youtube", "YouTube")]


def _e1_gap_note(src: "Sources", e: str, r1: float, r2: float) -> str:
    """Откъде идва разликата между линейния модел и градиентното усилване в E1 (проверката след пилота)."""
    g6 = src.m2(e, "R² градиентно усилване, дълбочина 6 (сверка)")
    g1 = src.m2(e, "R² градиентно усилване, дълбочина 1 (сверка)")
    g2 = src.m2(e, "R² градиентно усилване, дълбочина 2 (сверка)")
    add = src.m2(e, "R² адитивен (децилни интервали)")
    i10 = src.m2(e, "R² + взаимодействия на водещите 10")
    if not all(np.isfinite(v) for v in (g6, g1, g2, add)) or not np.isfinite(r1) or not r1:
        return ""
    parts = []
    same = abs(g6 - r1) < 5e-4
    parts.append(f"Градиентното усилване на вариант 1 върху данните на вариант 2 дава R² = {_f(g6)}"
                 + (" – колкото вариант 1." if same else f" (вариант 1: {_f(r1)})."))
    parts.append(f"Адитивни модели без взаимодействия: децилни интервали {_f(add)} ({add / r1:.0%}), дървета с дълбочина 1 "
                 f"{_f(g1)} ({g1 / r1:.0%}); с взаимодействия по двойки (дълбочина 2) {_f(g2)} ({g2 / r1:.0%})"
                 + (f"; линейна регресия с взаимодействия на водещите 10 признака {_f(i10)} ({i10 / r1:.0%})." if np.isfinite(i10) else "."))
    if g6 > r2:
        gap = g6 - r2
        add_share = (max(add, g1) - r2) / gap
        pair_share = (g2 - r2) / gap
        parts.append("От разликата между линейния модел и градиентното усилване адитивната нелинейност (по-добрият от "
                     "двата адитивни модела) "
                     + (f"затваря {add_share:.0%}" if add_share > 0.005 else "не затваря нищо")
                     + f", дърветата с дълбочина 2 (адитивно плюс взаимодействия по двойки) – {pair_share:.0%}; "
                     "останалото е от взаимодействия от по-висок ред."
                     + (" Разликата е главно във взаимодействията между признаците, не в нелинейността на отделните."
                        if pair_share > 2 * max(add_share, 0) else ""))
    return " ".join(parts) + " "


def _e4_signal_note(src: "Sources", alpha: float) -> str:
    """Защо значимостта и най-силният сигнал в E4 се различават (проверката след пилота)."""
    t1 = src.t1("E4", "корелации_със_сигналите.csv")
    pi = src.t2("E4", f"В2_E4_{_slug('Наличие и интензитет на сигналите')}.csv")
    main = src.t2("E4", "В2_E4_Връзка_на_сигналите_с_вниманието.csv")
    if t1 is None or pi is None or main is None:
        return ""
    v1 = t1.set_index("признак")
    p = pi.set_index("признак")
    m = main.set_index("признак")
    parts = []
    same_rho = int((np.abs(v1["Spearman ρ"] - p["Spearman ρ (за сравнение)"].reindex(v1.index).round(4)) < 1e-4).sum())
    parts.append(f"Spearman ρ върху данните на вариант 2 съвпада с вариант 1 при {same_rho} от {len(v1)} сигнала"
                 + (", т.е. данните са същите." if same_rho == len(v1) else "."))
    disputed = [f for f in v1.index if f in m.index and bool(v1.loc[f, "значимо"]) != bool(m.loc[f, "значимо"])]
    for f in disputed:
        r = p.loc[f]
        opposite = bool(r["наличие и интензитет с различен знак"])
        parts.append(f"{f} (в {r['дял x > 0']:.1%} от заглавията): ρ = {v1.loc[f, 'Spearman ρ']:+.4f}, r = {m.loc[f, 'r']:+.4f}; "
                     f"наличие {r['наличие: r с x > 0']:+.4f} (p = {r['наличие Sig.']:.2g}), интензитет сред x > 0 "
                     f"{r['интензитет: r сред x > 0']:+.4f} (p = {r['интензитет Sig.']:.2g})"
                     + (" – двете действат в различни посоки и в r на Pearson се неутрализират." if opposite else "."))
    best1, best2 = v1["Spearman ρ"].abs().idxmax(), m["r"].abs().idxmax()
    if best1 != best2 and best2 in p.index:
        r = p.loc[best2]
        parts.append(f"Най-силният сигнал е различен ({best1} по ρ, {best2} по r): при {best2} r отразява главно "
                     f"интензитета ({r['интензитет: r сред x > 0']:+.4f} сред x > 0 срещу {r['наличие: r с x > 0']:+.4f} "
                     "за наличието), а ρ при толкова много нули – главно наличието.")
    if disputed:
        mx = max(abs(v1.loc[f, "Spearman ρ"]) for f in disputed)
        parts.append(f"Спорните сигнали са с |ρ| ≤ {mx:.4f}; при n = {_f(float(m['n'].max()))} "
                     "значимостта им не носи съдържателна разлика.")
    if "95% ДИ" in v1:
        ci = v1["95% ДИ"].str.strip("[]").str.split(";", expand=True).astype(float)
        rho = v1["Spearman ρ"]
        outside = (rho < ci[0]) | (rho > ci[1])
        edge = ~outside & (((rho - ci[0]).abs() <= 0.0005) | ((rho - ci[1]).abs() <= 0.0005))   # ДИ е закръглен до 3 знака
        if outside.any() or edge.any():
            parts.append(f"Във вариант 1 точковата оценка е извън собствения си 95% ДИ при {int(outside.sum())} от {len(v1)} "
                         f"сигнала и на ръба на закръгления интервал при още {int(edge.sum())}: ρ и p са върху всички редове, "
                         "а бутстрапът – върху подизвадка от 100 000 реда (`bootstrap_metric_ci`, `RESAMPLING_LIMIT`). "
                         "Тези интервали не са на цитираните оценки.")
    return " ".join(parts) + " "


def _s2_ar_note(src: "Sources", t1, u1, d1) -> str:
    """Обяснение на разликата в значимостта в S2: автокорелация и AR(1) грешки (проверката след пилота)."""
    ar = src.t2("S2", f"В2_S2_{_slug('Тренд с AR(1) грешки (Prais-Winsten)')}.csv")
    main = src.t2("S2", "В2_S2_Обобщен_тренд_по_конструкти.csv")
    if ar is None or not len(ar):
        return ""
    ua, da = src.m2("S2", "значими възходящи (AR(1) грешки)"), src.m2("S2", "значими низходящи (AR(1) грешки)")
    changed = ar.loc[ar["значимо"].astype(bool) != ar["значимо с класически грешки"].astype(bool), "конструкт"].tolist()
    parts = []
    if main is not None and "Durbin-Watson" in main:
        parts.append(f"Остатъците от тренда са автокорелирани (Durbin-Watson {main['Durbin-Watson'].min():.2f}–"
                     f"{main['Durbin-Watson'].max():.2f}; ρ на AR(1) {ar['ρ (AR1)'].min():+.2f} до {ar['ρ (AR1)'].max():+.2f}), "
                     "затова класическите грешки са занижени.")
    parts.append(f"С AR(1) грешки (Prais-Winsten, BH): {_f(ua)} възходящи, {_f(da)} низходящи"
                 + (f" – колкото във вариант 1" if ua == u1 and da == d1 else f" (вариант 1: {_f(u1)} и {_f(d1)})")
                 + (f"; значимостта се сменя при {', '.join(changed)}." if changed else "."))
    if t1 is not None and "значимо" in t1:
        v1 = t1.set_index("конструкт")["значимо"].astype(bool)
        a = ar.set_index("конструкт")["значимо"].astype(bool)
        agree = int((v1.reindex(a.index) == a).sum())
        parts.append(f"Значимостта с AR(1) грешки съвпада с вариант 1 при {agree} от {len(a)} конструкта.")
        if agree == len(a) and changed:
            parts.append("Наклоните са същите, разликата е само в стандартните грешки: класическите не са подходящи "
                         "за тези редове, а AR(1) грешките дават извода на вариант 1 (Newey-West).")
        r = ar.set_index("конструкт")
        disputed = [c for c in a.index if v1.get(c) is not None and bool(v1[c]) != bool(a[c])]
        if disputed and {"Sig. (BH)", "Sig. точна ML", "Sig. без първия месец"} <= set(r.columns):
            det = "; ".join(f"{c} – q = {r.loc[c, 'Sig. (BH)']:.3f}, точна ML p = {r.loc[c, 'Sig. точна ML']:.3f}, "
                            f"без първия месец p = {r.loc[c, 'Sig. без първия месец']:.3f}" for c in disputed)
            fragile = [c for c in disputed if r.loc[c, "Sig. без първия месец"] > 0.05]
            rest = [c for c in a.index if c not in disputed]
            rest_stable = all(bool(r.loc[c, "значимо"]) == bool(r.loc[c, "значимо с класически грешки"]) == bool(v1[c])
                              == bool(r.loc[c, "Sig. точна ML"] < 0.05) for c in rest)
            parts.append(f"Различни от вариант 1 остават: {det}.")
            parts.append("Тези конструкти са на границата: значими са с AR(1) грешки, не са с Newey-West"
                         + (f", а при {', '.join(fragile)} значимостта зависи от един месец (първия)" if fragile else "")
                         + ". Изводът „няма обща ескалация“ не зависи от тях"
                         + ("; останалите конструкти имат една и съща значимост при класически, AR(1) и Newey-West "
                            "грешки и при точна ML." if rest_stable else "."))
    # Newey-West с броя лагове на вариант 1 и с обичайния брой
    nw12, nwl = "Sig. Newey-West, 12 лага (както във вариант 1)", "Sig. Newey-West, обичайно правило"
    if {nw12, nwl, "лагове (обичайно правило)"} <= set(ar.columns):
        lags = int(ar["лагове (обичайно правило)"].iloc[0])
        u12, d12 = (src.m2("S2", f"значими {k} (Newey-West, 12 лага (както във вариант 1))") for k in ("възходящи", "низходящи"))
        ul, dl = (src.m2("S2", f"значими {k} (Newey-West, обичаен брой лагове)") for k in ("възходящи", "низходящи"))
        rep = f"; възпроизвежда вариант 1 ({_f(u1)} и {_f(d1)})" if (u12, d12) == (u1, d1) else ""
        up = lambda n: "възходящ" if n == 1 else "възходящи"
        down = lambda n: "низходящ" if n == 1 else "низходящи"
        parts.append(f"Newey-West с 12 лага върху редовете на вариант 2: {_f(u12)} {up(u12)}, {_f(d12)} {down(d12)}{rep}. "
                     f"С обичайния брой лагове ({lags} при {int(ar['месеци'].iloc[0])} месеца): {_f(ul)} и {_f(dl)}"
                     + (" – броят лагове на вариант 1 не е причината за разликата." if (ul, dl) == (u12, d12) else "."))
    s9 = src.t2("S9", f"В2_S9_{_slug('Значимост на общия тренд при различни грешки')}.csv")
    if s9 is not None and main is not None:
        w = s9[s9["платформа"] == "web"].set_index("конструкт")
        m = main.set_index("конструкт")
        common = [c for c in m.index if c in w.index]
        same = sum(1 for c in common if np.isclose(m.loc[c, "промяна за година (SD)"], w.loc[c, "общ наклон (SD/год)"], atol=1e-9)
                   and np.isclose(m.loc[c, "Sig."], w.loc[c, "Sig. класически"], rtol=1e-6))
        if common and same == len(common) == len(m):
            parts.append(f"Редовете на S2 са редовете „обща средна“ за уеб в S9 (същите наклони и p при {same} от "
                         f"{len(m)} конструкта); разминаванията са същите като при уеб в S9, но BH тук е по {len(m)} конструкта.")
    return " ".join(parts) + " "


def _c2_optimum_note(src: "Sources", alpha: float) -> str:
    """Колко от оптимума в C2 идва от данните и колко е сигурен (проверката след пилота)."""
    hc3 = src.t2("C2", f"В2_C2_{_slug('Coefficients с грешки HC3')}.csv")
    sens = src.t2("C2", f"В2_C2_{_slug('Чувствителност на оптимума към λ')}.csv")
    curv = src.t2("C2", f"В2_C2_{_slug('Кривина: оценена и зададена')}.csv")
    boot = src.t2("C2", f"В2_C2_{_slug('Неопределеност на оптимума (бутстрап)')}.csv")
    if hc3 is None or sens is None or curv is None or boot is None:
        return ""
    parts = []
    v1 = src.t1("C2", "оценени_коефициенти_на_ae_δ.csv")
    if v1 is not None:
        same = int((np.abs(v1["ст. грешка"].to_numpy() - hc3["Std. Error (HC3)"].round(5).to_numpy()) < 1.5e-5).sum())
        parts.append(f"Грешките HC3 върху данните на вариант 2 съвпадат с вариант 1 при {same} от {len(v1)} члена.")
    changed = hc3.loc[hc3["значимостта се сменя"].astype(bool), "член"].tolist()
    parts.append("Значимостта при класически и при HC3 грешки е една и съща за всички членове." if not changed else
                 f"Значимостта се сменя при {', '.join(changed)}.")
    s1 = src.t1("C2", "чувствителност_на_оптимума.csv")
    if s1 is not None:
        j = s1.merge(sens, on=["λ_E", "λ_Δ"], suffixes=(" в1", " в2"))
        ok = int(((j["оптимален E в1"] - j["оптимален E в2"].round(3)).abs() < 1e-3).sum())
        parts.append(f"Таблицата на вариант 1 за чувствителността към λ се възпроизвежда при {ok} от {len(s1)} реда.")
    c = curv.set_index("ос")
    e, d = c.loc["E"], c.loc["Δ"]
    parts.append(f"Кривината на N по E е {e['дял на зададената']:.0%} зададена (β(E²) = {e['оценена кривина β (квадратичен член)']:+.4f}, "
                 f"p (HC3) = {e['Sig. (HC3) на β']:.3f}, срещу λ_E = {e['зададена кривина λ']:.2f}), по Δ – "
                 f"{d['дял на зададената']:.0%} (β(Δ²) = {d['оценена кривина β (квадратичен член)']:+.4f}, λ_Δ = {d['зададена кривина λ']:.2f}).")
    zero = sens[sens["λ_E"] == 0]
    rest = sens[sens["λ_E"] > 0]
    if len(zero) and bool(zero["E на ръба на мрежата"].astype(bool).all()):
        parts.append(f"При λ_E = 0 оптимумът по E е на ръба на мрежата ({zero['персентил на E*'].max():.0%} персентил): "
                     "данните сами не дават вътрешен оптимум по интензитета")
    else:
        parts.append("Данните сами дават вътрешен оптимум по интензитета")
    parts[-1] += (f"; при λ_E от {rest['λ_E'].min():.2f} до {rest['λ_E'].max():.2f} E* е от {rest['оптимален E'].max():.2f} до "
                  f"{rest['оптимален E'].min():.2f} SD ({rest['персентил на E*'].max():.0%}–{rest['персентил на E*'].min():.0%} персентил)."
                  if len(rest) else ".")
    floor = src.m2("C2", "дял на публикациите на пода на E")
    if np.isfinite(floor):
        parts.append(f"{floor:.0%} от заглавията са на пода на скалата (без нито един афективен маркер), затова „умерен“ "
                     "интензитет в SD е висок сред публикациите.")
    b = boot.set_index("бутстрап")
    if {"по двойки", "по медии"} <= set(b.index):
        p_, m_ = b.loc["по двойки"], b.loc["по медии"]
        parts.append(f"Бутстрап на оптимума при λ от метода ({int(p_['повторения'])} повторения): по двойки E* "
                     f"[{p_['E* 2,5 %']:.2f}; {p_['E* 97,5 %']:.2f}], Δ* [{p_['Δ* 2,5 %']:.2f}; {p_['Δ* 97,5 %']:.2f}]; "
                     f"по медии ({int(m_['единици'])}) E* [{m_['E* 2,5 %']:.2f}; {m_['E* 97,5 %']:.2f}], "
                     f"Δ* [{m_['Δ* 2,5 %']:.2f}; {m_['Δ* 97,5 %']:.2f}], β(E) > 0 в {m_['дял с β(E) > 0']:.0%} от повторенията"
                     + (f", E* на пода на скалата в {m_['дял с E* на пода на скалата']:.0%}" if m_["дял с E* на пода на скалата"] > 0 else "")
                     + ".")
        wide = (m_["E* 97,5 %"] - m_["E* 2,5 %"]) > 2 * (p_["E* 97,5 %"] - p_["E* 2,5 %"])
        if wide:
            parts.append("Двойките от една медия не са независими; при превземане на цели медии положението на оптимума "
                         "по E е много по-несигурно, отколкото изглежда по двойки. При толкова малко медии и този интервал е "
                         "груб – той е указание, не точна оценка.")
    return " ".join(parts) + " "


def _e3_corr_note(src: "Sources", suf: str) -> str:
    """Таблицата на вариант 1 с корелациите на индексите и интервалите ѝ (проверката след пилота)."""
    t1 = src.t1("E3" + suf, "корелации_на_признаците_за_натоварване.csv")
    t2 = src.t2("E3", f"В2_E3_{_slug('Корелации на признаците за натоварване' + suf)}.csv")
    if t1 is None or t2 is None or not len(t2):
        return ""
    v1, v2 = t1.set_index("признак"), t2.set_index("признак")
    common = [c for c in v1.index if c in v2.index]
    rho1, rho2 = v1.loc[common, "Spearman ρ"], v2.loc[common, "Spearman ρ (за сравнение)"]
    same = int((np.abs(rho1 - rho2.round(4)) < 1e-4).sum())
    parts = [f"Таблицата на вариант 1 „Корелации на признаците за натоварване“ (Spearman ρ върху суровите стойности, "
             f"без центриране по медия) не е част от метода на вариант 2; върху неговите данни ρ съвпада при {same} от {len(common)} индекса."]
    ci1 = v1.loc[common, "95% ДИ"].str.strip("[]").str.split(";", expand=True).astype(float)
    ci2 = v2.loc[common, "95% ДИ ρ (всички редове)"].str.strip("[]").str.split(";", expand=True).astype(float)
    outside = [c for c in common if not ci1.loc[c, 0] <= rho1[c] <= ci1.loc[c, 1]]
    clash = [c for c in common if bool(v1.loc[c, "значимо"]) == bool(ci1.loc[c, 0] <= 0 <= ci1.loc[c, 1])]
    ratio = float(((ci1[1] - ci1[0]) / (ci2[1] - ci2[0])).median())
    n = int(v2["n"].max())
    ci1_txt, ci2_txt = v1["95% ДИ"], v2["95% ДИ ρ (всички редове)"]
    if n > 100_000:
        out_txt = ", ".join(f"{c} (ρ = {rho1[c]:.4f}, ДИ {ci1_txt[c]}, върху всички редове {ci2_txt[c]})" for c in outside)
        clash_txt = ", ".join(f"{c} (ДИ {ci1_txt[c]}, q = {v1.loc[c, 'p (коригирано)']:.3f}; върху всички редове "
                              f"{ci2_txt[c]})" for c in clash)
        parts.append(f"При n = {_f(float(n))} интервалите на вариант 1 са бутстрап върху подизвадка от 100 000 реда "
                     f"(`bootstrap_metric_ci`): средно {ratio:.1f} пъти по-широки от интервала върху всички редове "
                     f"(при подизвадка се очаква √(n/100 000) = {np.sqrt(n / 100_000):.1f})"
                     + (f"; оценката е извън собствения си интервал при {out_txt}" if outside else "")
                     + (f"; интервалът противоречи на значимостта при {clash_txt}" if clash else "")
                     + ". Тези интервали не са на цитираните оценки.")
    else:
        parts.append(f"При n = {_f(float(n))} (под 100 000) интервалите на вариант 1 са върху всички редове и съвпадат с "
                     f"интервала на вариант 2 (отношение на ширините {ratio:.2f}).")
    sig_w = int(v2["значимо (r вътре, BH)"].astype(bool).sum())
    flip = [c for c in v2.index if bool(v2.loc[c, "знак ρ ≠ знак r вътре в медията"])]
    parts.append(f"Вътре в медията (центрирани стойности, както кривите) r на Pearson е значим при {sig_w} от {len(v2)} индекса"
                 + (f"; знакът на ρ и на r вътре в медията се различава при "
                    + ", ".join(f"{c} (ρ = {v2.loc[c, 'Spearman ρ (за сравнение)']:+.4f}, r вътре = {v2.loc[c, 'r вътре в медията']:+.4f})" for c in flip)
                    if flip else "; знакът на ρ и на r вътре в медията е един и същ при всички") + ".")
    return " ".join(parts) + " "


def _e5_cluster_note(src: "Sources", suf: str, l1: pd.DataFrame | None, alpha: float) -> str:
    """Откъде идва разликата в значимостта в E5: малко клъстери и различен въпрос (проверката след пилота)."""
    few = src.t2("E5", f"В2_E5_{_slug('Значимост при малко клъстери' + suf)}.csv")
    if few is None or not len(few) or l1 is None or "p" not in l1:
        return ""
    e = "E5" + suf
    G = src.m2(e, "оператори")
    f = few.set_index("признак")
    p1 = l1.set_index("признак")["p"].reindex(f.index)
    sig1 = p1 < alpha
    n1 = int(sig1.sum())
    z, t, w, wb = (int(f[c].astype(bool).sum()) for c in
                   ("значимо: z", "значимо: t с G − 1", "значимо: bootstrap", "значимо: bootstrap (BH)"))
    same_p = int((np.abs(f["Sig. клъстерирани, z (както във вариант 1)"] - p1) < 5e-4).sum())
    parts = [f"Клъстерираните p-стойности, сметнати както във вариант 1 (нормално разпределение, без корекция), "
             f"съвпадат с неговите при {same_p} от {len(f)} признака и дават {z} значими (вариант 1: {n1})."]
    has_op = "Sig. (BH) тест върху операторите" in f
    op = f["Sig. (BH) тест върху операторите"] < alpha if has_op else None
    parts.append(f"При {_f(G)} оператора (клъстера) значими са: с t с G − 1 ст. св. {t}; с wild cluster bootstrap {w}, "
                 f"след BH {wb}" + (f"; при теста върху операторите {int(op.sum())}." if has_op else "."))
    boot = f["значимо: bootstrap (BH)"].astype(bool)
    lost = [c for c in f.index if sig1[c] and not boot[c]]
    if lost:
        parts.append("Значими във вариант 1, но не и при bootstrap с BH: "
                     + ", ".join(f"{c} (p = {f.loc[c, 'Sig. wild cluster bootstrap']:.3f}, q = {f.loc[c, 'Sig. (BH) wild cluster bootstrap']:.3f})"
                                 for c in lost) + ".")
    uneven, only_op = [], []
    if has_op:
        uneven = [c for c in f.index if boot[c] and not op[c]]
        only_op = [c for c in f.index if op[c] and not boot[c]]
        if only_op:
            parts.append("Обратното – значими при теста върху операторите, но не и при bootstrap с BH: "
                         + ", ".join(f"{c} (q = {f.loc[c, 'Sig. (BH) тест върху операторите']:.3f} срещу "
                                     f"{f.loc[c, 'Sig. (BH) wild cluster bootstrap']:.3f})" for c in only_op) + ".")
        if uneven:
            parts.append("Значими като средно вътрешно влияние (bootstrap с BH), но не и при теста върху операторите: "
                         + ", ".join(f"{c} (q = {f.loc[c, 'Sig. (BH) тест върху операторите']:.3f})" for c in uneven)
                         + "; коефициентите им по оператори не са систематично от едната страна на нулата – обединеният "
                           "тест претегля по брой публикации, тестът върху операторите дава равна тежест на всеки оператор.")
    if z == n1 and wb < n1:
        parts.append(f"Значимостта на вариант 1 е отчасти оптимистична: при {_f(G)} клъстера клъстерираните грешки с "
                     "нормално разпределение дават занижени p-стойности, а вариант 1 не коригира за 15-те сравнения"
                     + (f". От {n1} значими във вариант 1 {len(lost)} отпадат при bootstrap с BH (малко клъстери и "
                        f"корекция), още {sum(sig1[c] for c in uneven)} – при теста върху операторите (различен въпрос)"
                        + ((f"; {len(only_op)} " + ("е значим" if len(only_op) == 1 else "са значими")
                            + " само при теста върху операторите.") if only_op else ".")
                        if has_op else "."))
    elif z == n1 and wb == n1:
        parts.append("Значимостта на вариант 1 се запазва и при малко клъстери"
                     + ("; разликата с теста върху операторите идва от различния въпрос." if has_op and int(op.sum()) < n1 else "."))
    return " ".join(parts) + " "


def _s10_weight_note(src: "Sources", differing: set, j: pd.DataFrame) -> str:
    """Обяснение, когато обърнатият знак в S10 е различен в двата варианта (проверката след пилота)."""
    wt = src.t2("S10", f"В2_S10_{_slug('Вътрешна оценка при различно претегляне')}.csv")
    if wt is None or not len(wt):
        return ""
    w = wt.set_index("конструкт")
    v1a, fe_u = "алгоритъм на вариант 1", "фиксирани ефекти, непретеглени"
    mean_w = "средна на наклоните, претеглена по обем"
    parts = []
    # 1) възпроизвежда ли се вариант 1 върху данните на вариант 2 (таблицата му е закръглена до 4 знака)
    if v1a in w.columns:
        jj = j.set_index("конструкт").join(w[[v1a]], how="inner")
        rep = int((jj[v1a].round(4) == jj["вътрешен β (SD/год)"].round(4)).sum())
        parts.append(f"Алгоритъмът на вариант 1 (центриране по оператор без тегла, после регресия, претеглена по "
                     f"публикации) върху панела на вариант 2 възпроизвежда вътрешния му наклон при {rep} от {len(jj)} "
                     "конструкта: данните са същите, различава се оценката.")
    # 2) кои конструкти не минават правилото за величината и дали разликата изчезва без претегляне
    a, b = j.set_index("конструкт")["вътрешен β (SD/год)"], j.set_index("конструкт")["среден наклон по оператори (SD/год)"]
    off = [c for c in a.index if abs(a[c] - b[c]) > max(0.003, 0.5 * abs(a[c]))]
    if off and fe_u in w.columns:
        gone = [c for c in off if c in w.index and abs(w.loc[c, fe_u] - b[c]) <= max(0.003, 0.5 * abs(w.loc[c, fe_u]))]
        cells = "; ".join(f"{c} {a[c]:+.4f} срещу {b[c]:+.4f} (без тегла {w.loc[c, fe_u]:+.4f})" for c in off if c in w.index)
        parts.append(f"Величината се различава повече от правилото при {len(off)} конструкта – вариант 1 срещу "
                     f"вариант 2: {cells}. "
                     + (f"Без теглата разликата остава в правилото при {len(gone)} от {len(off)}: идва от претеглянето."
                        if gone else "Разликата не изчезва и без теглата."))
    # 3) обърнатият знак, когато е различен в двата варианта
    for c in sorted(differing):
        if c not in w.index:
            continue
        r = w.loc[c]
        weighted_flip = bool(r[f"обръща знака: {v1a}"])
        unweighted_flip = bool(r[f"обръща знака: {fe_u}"])
        if weighted_flip != unweighted_flip:
            parts.append(f"{c.capitalize()}: алгоритъмът на вариант 1 дава {r[v1a]:+.4f} SD/год, без претегляне "
                         f"{r[fe_u]:+.4f}; средната на наклоните е {r['средна на наклоните (основна)']:+.4f}, "
                         f"претеглена по обем {r[mean_w]:+.4f}; общата крива е {r['обща крива (SD/год)']:+.4f}. "
                         "Знакът се обръща само без претегляне"
                         + (": големите медии и малките вървят в различни посоки"
                            if abs(r["Spearman ρ наклон ↔ обем"]) >= 0.3 else "")
                         + f" (Spearman ρ наклон ↔ обем {r['Spearman ρ наклон ↔ обем']:+.2f}). "
                         "Двата варианта отговарят на различен въпрос – средната публикация срещу средната медия.")
        else:
            parts.append(f"{c.capitalize()}: обръщането не зависи от претеглянето "
                         f"(алгоритъм на вариант 1 {r[v1a]:+.4f}, без претегляне {r[fe_u]:+.4f} SD/год).")
    # 4) особеностите на грешките във вариант 1 (`_ols` в s10_panel.py; не се поправят)
    s1, s2 = src.m1("S10", "значими вътрешни трендове"), src.m2("S10", "значими вътрешни трендове")
    n_out = src.m1("S10", "оператори")
    parts.append(f"Грешките на вариант 1 са клъстерирани по оператор с нормално разпределение при {_f(n_out)} клъстера, "
                 "а поправката за погълнатите степени на свобода е приложена към стандартната грешка, но не и към "
                 "p-стойността (`_ols` в `s10_panel.py`). И двете правят p на вариант 1 по-малка, отколкото би била."
                 + (" Изводът не зависи от тях: и в двата варианта няма значим вътрешен тренд."
                    if np.isfinite(s1) and np.isfinite(s2) and s1 == 0 and s2 == 0 else ""))
    return (" ".join(parts) + " ") if parts else ""


def _e2_time_note(src: "Sources", e: str) -> str:
    """Изводите на E2 по периоди – от таблицата „R² по осмини“ на E1 (същото разделяне; без нови изчисления)."""
    suf = e[len("E2"):]
    t = src.t2("E1", f"В2_E1_{_slug('Предсказуемост във времето: R² по осмини от периода' + suf)}.csv")
    if t is None or len(t) < 3:
        return ""
    t = t.set_index("признаци")
    single = t.drop(index="всички признаци")
    best, top = single.idxmax(), single.max()
    gain = t.loc["всички признаци"] - top
    rel = gain / top
    n = len(t.columns)
    counts = best.value_counts()
    main = counts.index[0]
    others = [f"{m} в {', '.join(str(i + 1) for i, b in enumerate(best) if b == m)}" for m in counts.index[1:]]
    parts = [f"По периоди (таблицата на E1 „R² по осмини“; линеен модел, R² в извадката за всяка осмина): прирастът от "
             f"съчетаването е положителен в {int((gain > 0).sum())} от {n} осмини, относителният прираст е от {rel.min():.0%} "
             f"до {rel.max():.0%}; най-добрата единична модалност е {main} в {int(counts.iloc[0])} от {n}"
             + (f", {'; '.join(others)} (по номер на осмината)" if others else "") + "."]
    if int((gain > 0).sum()) == n:
        parts.append("Посоката на извода е устойчива и във времето; размерът на прираста не е.")
    lead = single.loc[main]
    lead_ratio = lead.iloc[-1] / max(lead.iloc[0], 1e-3)
    for m in single.index:
        v = single.loc[m]
        ratio = v.iloc[-1] / max(v.iloc[0], 1e-3)
        if m != main and ratio > 3 and ratio > 2 * lead_ratio and v.max() > 0.02:
            parts.append(f"{m.capitalize()} расте с времето ({v.iloc[0]:.3f} → {v.iloc[-1]:.3f}), докато {main} е "
                         f"{single.loc[main].iloc[0]:.3f} → {single.loc[main].iloc[-1]:.3f}.")
    return " ".join(parts) + " "


def _e1_time_note(src: "Sources", e: str, suf: str) -> str:
    """Предсказуемостта във времето в E1 (проверката след пилота)."""
    sp = src.t2("E1", f"В2_E1_{_slug('Предсказуемост във времето: обратно разделяне' + suf)}.csv")
    pr = src.t2("E1", f"В2_E1_{_slug('Предсказуемост във времето: R² по осмини от периода' + suf)}.csv")
    if sp is None or pr is None or not len(pr):
        return ""
    fwd, rev = sp.iloc[0], sp.iloc[1]
    allf = pr.iloc[0, 1:].astype(float)
    cols = list(allf.index)
    parts = []
    if fwd["R² част за проверка"] > fwd["R² обучаваща част"]:
        parts.append(f"R² върху периода за проверка ({fwd['R² част за проверка']:.4f}) е по-голям от R² върху обучаващата "
                     f"част ({fwd['R² обучаваща част']:.4f}), обратно на обичайното.")
    parts.append(f"Оценен поотделно във всяка осмина от периода (по дата на публикуване), R² в извадката е от "
                 f"{allf.iloc[0]:.3f} в първата ({cols[0].split('(от ')[1].rstrip(')')}) до {allf.iloc[-1]:.3f} в последната; "
                 f"най-голям {allf.max():.3f}, най-малък {allf.min():.3f}.")
    grow = []
    for _, r in pr.iloc[1:].iterrows():
        v = r.iloc[1:].astype(float)
        if v.iloc[0] < v.iloc[-1] and v.max() > 0.005:
            grow.append(f"{r['признаци']} {v.iloc[0]:.3f} → {v.iloc[-1]:.3f}")
    if grow:
        parts.append("По модалности (първа → последна осмина): " + "; ".join(grow) + ".")
    parts.append(f"Обратно разделяне (обучение върху късните 25 %, проверка върху ранните 75 %): R² {rev['R² част за проверка']:.4f}"
                 + (" – моделът от късния период не предсказва ранния по-добре от средната." if rev["R² част за проверка"] < 0
                    else " – моделът от късния период почти не предсказва ранния." if rev["R² част за проверка"] < 0.02 else "."))
    if allf.iloc[-1] > 2 * allf.iloc[0]:
        parts.append("Предсказуемостта расте с времето, а периодът за проверка е най-късният. Затова R² и на двата варианта "
                     "(и на градиентното усилване на вариант 1) е стойност за края на периода, не за целия период.")
    return " ".join(parts) + " "


def _e5_pivot_note(src: "Sources", e: str, suf: str) -> str:
    """Водещите 15 в E5 при друг избор на отпадналия линейно зависим признак (проверката след пилота)."""
    t = src.t2("E5", f"В2_E5_{_slug('Водещи признаци при друг избор на отпадналия признак' + suf)}.csv")
    if t is None or len(t) < 2:
        return ""
    t["както в основния модел"] = t["както в основния модел"].astype(bool)
    base = t[t["както в основния модел"]]
    other = t[~t["както в основния модел"]]
    dropped = src.s2(e, "отпаднали линейно зависими") or ""
    changed = other[other["сменени признака"] > 0]
    st_lo, st_hi = int(t["устойчиви коефициенти"].min()), int(t["устойчиви коефициенти"].max())
    parts = [f"Два признака са в точни тъждества (t_lix = t_avg_sent_len + 100 · t_long_word_share; t_valence = "
             f"t_positive − t_negative); кой от тях отпада, решава QR с пивотиране (тук: {dropped}), както във вариант 1. "
             f"При {len(other)} други допустими избора R² в рамките е {other['R² в рамките'].min():.4f}–"
             f"{other['R² в рамките'].max():.4f} (основният модел: {float(base['R² в рамките'].iloc[0]):.4f}); устойчивите "
             f"коефициенти са " + (f"{st_lo} при всички избори." if st_lo == st_hi else f"от {st_lo} до {st_hi}.")]
    if len(changed):
        gone, came = set(), {}
        for _, r in changed.iterrows():
            gone |= {x.strip() for x in str(r["излизат"]).split(";") if x.strip() and x.strip() != "nan"}
            for x in str(r["влизат"]).split(";"):
                x = x.strip()
                if x and x != "nan" and "(" in x:
                    name, b = x.split(" (")
                    came.setdefault(name, []).append(float(b.rstrip(")")))
        came_txt = ", ".join(f"{n} (β {min(v):+.4f})" if np.isclose(min(v), max(v)) else f"{n} (β от {min(v):+.4f} до {max(v):+.4f})"
                             for n, v in sorted(came.items()))
        parts.append(f"Водещите 15 се сменят при {len(changed)} от {len(other)} избора; в някой от тях излизат "
                     f"{', '.join(sorted(gone))} и влизат {came_txt}.")
        top = [x.strip() for x in str(base["водещи 15"].iloc[0]).split(",")]
        drop_set = {x.strip() for x in dropped.split(",")}
        for g in (("t_lix", "t_avg_sent_len", "t_long_word_share"), ("t_valence", "t_positive", "t_negative")):
            for c in g:
                if c in top:
                    mates = [x for x in g if x != c and x not in drop_set]
                    if mates:
                        one = len(mates) == 1
                        parts.append(f"{c} е във водещите 15, а в модела е и {', '.join(mates)}, "
                                     f"{'с който' if one else 'с които'} е в едно тъждество: коефициентът му е ефект при "
                                     f"{'неизменен' if one else 'неизменни'} {', '.join(mates)}"
                                     + (" (за t_lix при същата дължина на изреченията това е ефектът на дела на дългите думи)"
                                        if c == "t_lix" else "") + ", а не на самия признак.")
        parts.append("Отделният коефициент на признак от тъждество не е определен сам по себе си; определено е само "
                     "съчетанието. Такива признаци се цитират заедно със съставките си.")
    else:
        parts.append("Водещите 15 не се сменят при нито един избор.")
    return " ".join(parts) + " "


def _s9_interaction_note(src: "Sources") -> str:
    """Третата част на разлагането в S9 – взаимодействието – и кои обръщания идват от него (проверката след пилота)."""
    t = src.t2("S9", f"В2_S9_{_slug('Разлагане с взаимодействие')}.csv")
    if t is None or not len(t):
        return ""
    for c in ("съставът обръща посоката", "съставът сам обръща посоката", "значимо след BH: AR(1) грешки"):
        t[c] = t[c].astype(bool)
    ratio = t["|взаимодействие| / |общ наклон|"]
    fl = t[t["съставът обръща посоката"]]
    alone, inter = fl[fl["съставът сам обръща посоката"]], fl[~fl["съставът сам обръща посоката"]]
    name = lambda r: f"{r['конструкт']} ({r['платформа']})"
    parts = [f"Общият наклон има и трета част – взаимодействието между дялове и равнища (общ − поведение − състав), "
             f"което етикетът и делът на състава не показват: медиана на |взаимодействие| / |общ наклон| {ratio.median():.2f}, "
             f"над половината при {int((ratio > 0.5).sum())} от {len(t)} двойки."]
    if len(fl):
        parts.append(f"От {len(fl)} обърнати двойки съставът сам обръща посоката (|състав| > |поведение| при обратен знак) "
                     f"при {len(alone)}" + (f": {', '.join(name(r) for _, r in alone.iterrows())}" if len(alone) else "") + ".")
        if len(inter):
            parts.append(f"При {len(inter)} обръщането идва от взаимодействието, не от състава: "
                         + "; ".join(f"{name(r)} – поведение {r['поведенчески']:+.4f}, състав {r['съставов']:+.4f}, "
                                     f"взаимодействие {r['взаимодействие']:+.4f}" for _, r in inter.iterrows())
                         + ". За тях етикетът „съставът обръща посоката“ не е точно описание.")
        key = t[(t["платформа"] == "web") & (t["конструкт"] == "негативност")]
        if len(key) and bool(key.iloc[0]["съставът обръща посоката"]):
            parts.append("Водещият пример (негативност в уеб) е от първата група."
                         if bool(key.iloc[0]["съставът сам обръща посоката"]) else
                         "Водещият пример (негативност в уеб) е от втората група.")
        ns = int((~fl["значимо след BH: AR(1) грешки"]).sum())
        if ns == len(fl):
            parts.append("И при двете групи общият тренд не е значим с AR(1) грешки.")
    dom_v1 = src.m2("S9", "преобладаващ състав (дефиницията на вариант 1)")
    dom_c = src.m2("S9", "преобладаващ състав: съставът е най-голямата от трите части")
    dom_i = src.m2("S9", "преобладаващ състав: взаимодействието е най-голямата от трите части")
    if np.isfinite(dom_v1) and np.isfinite(dom_c) and dom_c < dom_v1:
        parts.append(f"„Преобладаващ състав“ (|с| / (|п| + |с|) > 0,5) имат {_f(dom_v1)} двойки, но съставът е най-голямата "
                     f"от трите части само при {_f(dom_c)}" + (f"; при {_f(dom_i)} най-голямо е взаимодействието" if dom_i else "") + ".")
    rt = src.t2("S9", f"В2_S9_{_slug('Facebook: двата пътя на данните')}.csv")
    if rt is not None and len(rt):
        for c in [c for c in rt.columns if c.startswith("еднакъв знак") or c.startswith("обръща")]:
            rt[c] = rt[c].astype(bool)
        bad = rt[~(rt["еднакъв знак: общ наклон"] & rt["еднакъв знак: поведенчески"] & rt["еднакъв знак: съставов"])]
        good = rt[~rt.index.isin(bad.index)]
        parts.append(f"Facebook по двата пътя (изнесените таблици и агрегатите от Meta Content Library – едни и същи публикации, "
                     f"но конструктите в агрегатите са сметнати и стандартизирани в изследователската среда): от {len(rt)} конструкта "
                     f"знаците на трите наклона съвпадат при {len(good)}"
                     + (f" (r на общия ред {good['r: обща средна'].min():.2f}–{good['r: обща средна'].max():.2f})" if len(good) else "") + ".")
        if len(bad):
            parts.append("Различават се: " + "; ".join(
                f"{r['конструкт']} (r на общия ред {r['r: обща средна']:.2f}, на поведението {r['r: при постоянни дялове']:.2f}, "
                f"на състава {r['r: при постоянни равнища']:.2f}; общ наклон {r['общ наклон: изнесени таблици']:+.4f} срещу "
                f"{r['общ наклон: Content Library']:+.4f})" for _, r in bad.iterrows())
                + ". За тях разлагането във Facebook зависи от пътя на данните.")
        fa, fc = set(rt.loc[rt["обръща посоката: изнесени таблици"], "конструкт"]), set(rt.loc[rt["обръща посоката: Content Library"], "конструкт"])
        if fa != fc:
            parts.append(f"Обърнатата посока при общите конструкти: изнесени таблици – {', '.join(sorted(fa)) or 'няма'}; "
                         f"Content Library – {', '.join(sorted(fc)) or 'няма'}.")
    return " ".join(parts) + " "


def _s9_sig_note(src: "Sources", j: pd.DataFrame, alpha: float) -> str:
    """Защо значимостта на общия тренд в S9 се различава в двата варианта (проверката след пилота)."""
    sg = src.t2("S9", f"В2_S9_{_slug('Значимост на общия тренд при различни грешки')}.csv")
    if sg is None or not len(sg):
        return ""
    nw = [c for c in sg.columns if c.startswith("Sig. Newey-West") and "вариант 1" in c][0]
    ratio = [c for c in sg.columns if c.startswith("грешка Newey-West")][0]
    lags = nw.split(",")[1].strip().split(" ")[0]
    keys = ["платформа", "конструкт"]
    m = j[keys + ["p (общ)", "p (коригирано)", "Sig. (общ)", "общият тренд е значим"]].merge(sg, on=keys)
    rep = int((m[nw].round(4) == m["p (общ)"].round(4)).sum())
    sig1 = m["p (коригирано)"] < alpha
    sig2 = m["общият тренд е значим"].astype(bool)
    off = m[sig1 != sig2]
    parts = [f"Newey-West с {lags} лага върху редовете на вариант 2 възпроизвежда p-стойността на вариант 1 при "
             f"{rep} от {len(m)} двойки: данните са същите, различават се грешките."]
    if len(off):
        up = off[off[ratio] > 1]
        down = off[off[ratio] <= 1]

        def lst(d):
            return "; ".join(f"{r['конструкт']} ({r['платформа']}, {int(r['месеци'])} мес.): p {r['p (общ)']:.3f} срещу "
                             f"{r['Sig. (общ)']:.3f}, грешка NW/класическа {r[ratio]:.2f}, ρ {r['ρ (AR(1))']:.2f}"
                             for _, r in d.iterrows())
        parts.append(f"Значимостта след BH се различава при {len(off)} двойки (по-долу некоригираните p: вариант 1 "
                     "срещу вариант 2).")
        if len(up):
            parts.append(f"Значими само във вариант 2 ({len(up)}): {lst(up)}. Редовете са автокорелирани и "
                         "класическата грешка е по-малка от тази на Newey-West – класическата p е занижена.")
        if len(down):
            lo, hi = int(down["месеци"].min()), int(down["месеци"].max())
            span = f"{lo}" if lo == hi else f"{lo}–{hi}"
            parts.append(f"Значими само във вариант 1 ({len(down)}): {lst(down)}. Тук грешката на Newey-West е по-малка "
                         f"от класическата: при {lags} лага на ред от {span} месеца оценката ѝ е занижена.")
    small = sg[sg[ratio] < 1]
    by = sg.groupby("платформа").agg(n=("месеци", "first"), k=(ratio, "size"), s=(ratio, lambda x: int((x < 1).sum())))
    parts.append(f"Грешката на Newey-West с {lags} лага е по-малка от класическата при {len(small)} от {len(sg)} двойки: "
                 + ", ".join(f"{pl} ({int(r['n'])} мес.) {r['s']} от {r['k']}" for pl, r in by.iterrows()) + ".")
    cnt = {k: int(sg[c].astype(bool).sum()) for k, c in (
        ("класически", "значимо след BH: класически"), (f"Newey-West, {lags} лага", f"значимо след BH: Newey-West, {lags} лага"),
        ("Newey-West, обичайно правило", "значимо след BH: Newey-West, обичайно правило"),
        ("AR(1) грешки", "значимо след BH: AR(1) грешки"))}
    parts.append("Значими общи трендове след BH: " + "; ".join(f"{k} {v}" for k, v in cnt.items()) + ".")
    if len(off) and len(off[off[ratio] > 1]) and len(off[off[ratio] <= 1]):
        parts.append("Равният брой значими в двата варианта не значи съгласие: отклоненията са в противоположни посоки.")
    fl = sg[sg["съставът обръща посоката"].astype(bool)]
    if len(fl):
        parts.append(f"При AR(1) грешки общият тренд не е значим при {int((~fl['значимо след BH: AR(1) грешки'].astype(bool)).sum())} "
                     f"от {len(fl)} обърнати двойки.")
    return " ".join(parts) + " "


def _s9_label_note(src: "Sources", j: pd.DataFrame, k) -> str:
    """Колко устойчив е етикетът „съставът обръща посоката“ в S9 (проверката след пилота)."""
    parts = []
    sens = src.t2("S9", f"В2_S9_{_slug('Устойчивост при различна дължина на периодите')}.csv")
    if k is not None:
        same_comp = bool(np.sign(k["поведенчески"]) == np.sign(k["постоянен състав за година"])
                         and np.sign(k["съставов"]) == np.sign(k["структурни промени за година"]))
        parts.append(f"Компонентите {'съвпадат' if same_comp else 'не съвпадат'} по знак: поведение "
                     f"{k['поведенчески']:+.4f} срещу {k['постоянен състав за година']:+.4f}, състав "
                     f"{k['съставов']:+.4f} срещу {k['структурни промени за година']:+.4f} SD/год; различава се знакът на "
                     f"общото изменение ({k['общ наклон (SD/год)']:+.4f}, p = {k['p (общ)']:.2f} във вариант 1; "
                     f"{k['общо за година (SD/год)']:+.4f} във вариант 2), а по него се определя етикетът.")
        if sens is not None:
            s = sens[(sens["платформа"] == "web") & (sens["конструкт"] == "негативност")]
            if len(s):
                s = s.iloc[0]
                parts.append(f"Във вариант 2 с периоди от {', '.join(c.split()[2] for c in sens.columns if c.startswith('обръща при ') and 'мес.' in c)} "
                             f"месеца съставът обръща посоката при {int(s['обръща при (брой периоди)'])} от "
                             f"{int(s['проверени периоди'])}; поведението е между {s['постоянен състав: най-малко']:+.4f} и "
                             f"{s['постоянен състав: най-много']:+.4f}, съставът – между {s['структурни промени: най-малко']:+.4f} "
                             f"и {s['структурни промени: най-много']:+.4f} SD/год.")
    if sens is not None and len(sens):
        unstable = int((~sens["етикетът е устойчив"].astype(bool)).sum())
        lo = src.m2("S9", "обърнати двойки при друга дължина на периодите: най-малко")
        hi = src.m2("S9", "обърнати двойки при друга дължина на периодите: най-много")
        parts.append(f"Етикетът се сменя с дължината на периодите при {unstable} от {len(sens)} двойки; "
                     f"обърнатите двойки са от {_f(lo)} до {_f(hi)}.")
    diff = j[j["съставът обръща посоката_x"].astype(bool) != j["съставът обръща посоката_y"].astype(bool)]
    if len(diff):
        ns = int((diff["p (общ)"] > 0.05).sum())
        parts.append(f"От {len(diff)} двойки с различен етикет при {ns} общият наклон във вариант 1 не е значим (p > 0,05).")
    gap = (j["общ наклон (SD/год)"] - (j["поведенчески"] + j["съставов"])).abs()
    parts.append(f"Във вариант 1 компонентите не дават точно общия наклон (медиана на разликата {gap.median():.4f} SD/год).")
    if k is not None and sens is not None and len(parts) >= 2:
        s = sens[(sens["платформа"] == "web") & (sens["конструкт"] == "негативност")]
        if len(s) and not bool(s.iloc[0]["етикетът е устойчив"]) and bool(
                s.iloc[0]["постоянен състав: знакът е устойчив"]) and bool(s.iloc[0]["структурни промени: знакът е устойчив"]):
            parts.append("За негативността в уеб устойчиво е, че поведението и съставът действат в противоположни посоки "
                         "и почти се неутрализират; дали „съставът обръща посоката“ зависи от знака на общо изменение, "
                         "близко до нула. Броят на обърнатите двойки не е устойчива величина.")
    return " ".join(parts) + " "


def _s2_outlet_note(src: "Sources") -> str:
    """Трендовете по медии в S2 при различни грешки (проверката след пилота)."""
    t = src.t2("S2", f"В2_S2_{_slug('Тренд по медии при различни грешки')}.csv")
    v1 = src.t1("S2", "тренд_по_медии.csv")
    if t is None or not len(t):
        return ""
    k = ["медия", "конструкт"]
    flag = lambda key: t[f"значимо след BH: {key}"].astype(bool)
    up = t["промяна за година (SD)"] > 0
    parts = []
    if v1 is not None and "значимо" in v1:
        j = t.merge(v1[k + ["промяна за година (SD)", "значимо"]].rename(
            columns={"промяна за година (SD)": "наклон в1", "значимо": "значимо в1"}), on=k)
        same_slope = int((j["наклон в1"].round(4) == j["промяна за година (SD)"].round(4)).sum())
        nw = j["значимо след BH: Newey-West, 12 лага"].astype(bool)
        rep = int((nw == j["значимо в1"].astype(bool)).sum())
        cl = j["значимо след BH: класически"].astype(bool)
        parts.append(f"Таблицата „Тренд по медии“ (не е в сравнителната таблица): наклоните съвпадат с вариант 1 при "
                     f"{same_slope} от {len(j)} двойки медия × конструкт; Newey-West с 12 лага възпроизвежда значимостта "
                     f"на вариант 1 при {rep} от {len(j)}; с класически грешки тя съвпада при {int((cl == j['значимо в1'].astype(bool)).sum())}.")
    only_cl = t[flag("класически") & ~flag("Newey-West, 12 лага")]
    only_nw = t[flag("Newey-West, 12 лага") & ~flag("класически")]
    if len(only_cl):
        parts.append(f"Значими само с класически грешки: {len(only_cl)} (Durbin-Watson {only_cl['Durbin-Watson'].min():.2f}–"
                     f"{only_cl['Durbin-Watson'].max():.2f}: положителна автокорелация, класическата p е занижена).")
    if len(only_nw):
        parts.append(f"Значими само с Newey-West, 12 лага: {len(only_nw)} – "
                     + ", ".join(f"{r['конструкт']} ({r['медия']})" for _, r in only_nw.iterrows())
                     + f" (Durbin-Watson {only_nw['Durbin-Watson'].min():.2f}–{only_nw['Durbin-Watson'].max():.2f}: без "
                       "положителна автокорелация, а грешката на Newey-West с 12 лага е по-малка от класическата).")
    cnt = "; ".join(f"{key} {int((flag(key) & up).sum())} и {int((flag(key) & ~up).sum())}"
                    for key in ("класически", "Newey-West, 12 лага", "Newey-West, обичайно правило", "AR(1) грешки"))
    parts.append(f"Значими възходящи и низходящи по медии след BH (по {len(t)} двойки): {cnt}.")
    return " ".join(parts) + " "


def _c2_hetero_note(src: "Sources", alpha: float) -> str:
    """Повърхността на C2 по периоди и по медии (проверката след пилота)."""
    t = src.t2("C2", f"В2_C2_{_slug('Повърхността по периоди и по медии')}.csv")
    if t is None or len(t) < 3:
        return ""
    base = t.iloc[0]
    parts = []
    stable = {}
    for kind, label in (("период", "четвъртини от периода"), ("медия", "медии с поне 500 двойки")):
        s = t[t["разрез"] == kind]
        if not len(s):
            continue
        txt = []
        for term in ("E", "Δ"):
            same = np.sign(s[f"B {term}"]) == np.sign(base[f"B {term}"])
            sig_same = int((same & (s[f"Sig. (HC3) {term}"] < alpha)).sum())
            sig_opp = int((~same & (s[f"Sig. (HC3) {term}"] < alpha)).sum())
            stable.setdefault(term, []).append(int(same.sum()) == len(s) and sig_opp == 0)
            txt.append(f"β({term}) е със знака на целия модел ({base[f'B {term}']:+.3f}) в {int(same.sum())} от {len(s)}, "
                       f"значим с него в {sig_same}" + (f", значим с обратен знак в {sig_opp}" if sig_opp else ""))
        parts.append(f"По {label}: " + "; ".join(txt) + ".")
        if kind == "период":
            parts.append("β(E) по четвъртини: " + "; ".join(
                f"{r['извадка']} {r['B E']:+.3f} (p {r['Sig. (HC3) E']:.3f}), E* {r['оптимален E']:.2f}" for _, r in s.iterrows()) + ".")
        else:
            for term in ("E", "Δ"):
                opp = s[(np.sign(s[f"B {term}"]) != np.sign(base[f"B {term}"])) & (s[f"Sig. (HC3) {term}"] < alpha)]
                if len(opp):
                    parts.append(f"Значим обратен знак на β({term}): " + "; ".join(
                        f"{r['извадка']} ({int(r['двойки'])} двойки, β {r[f'B {term}']:+.3f})" for _, r in opp.iterrows()) + ".")
    per_e, per_d = (stable.get(k, [None])[0] for k in ("E", "Δ"))
    if per_d and per_e is False:
        parts.append("По периоди ефектът на дисонанса е устойчив, а ефектът на интензитета – не: „дисонанс под средния“ е "
                     "по-сигурната част от извода, „умерен интензитет“ зависи от периода.")
    t2 = src.t2("C2", f"В2_C2_{_slug('Повърхността без медиите с обратен знак на β(E)')}.csv")
    if t2 is not None and len(t2) > 1:
        w, per = t2.iloc[0], t2.iloc[1:]
        same = int((np.sign(per["B E"]) == np.sign(base["B E"])).sum())
        sig_same = int(((np.sign(per["B E"]) == np.sign(base["B E"])) & (per["Sig. (HC3) E"] < alpha)).sum())
        opp = int(((np.sign(per["B E"]) != np.sign(base["B E"])) & (per["Sig. (HC3) E"] < alpha)).sum())
        parts.append(f"Без медиите със значим обратен знак на β(E) ({w['изключени']}; {_f(w['двойки'])} двойки остават): "
                     f"β(E) {base['B E']:+.3f} → {w['B E']:+.3f}, β(E²) {base['B E²']:+.4f} (p {base['Sig. (HC3) E²']:.3f}) → "
                     f"{w['B E²']:+.4f} (p {w['Sig. (HC3) E²']:.3f}), E* {base['оптимален E']:.2f} → {w['оптимален E']:.2f} "
                     f"({100 * w['персентил на E*']:.0f}-и персентил); по четвъртини β(E) е със знака на целия модел в {same} от "
                     f"{len(per)}, значим с него в {sig_same}" + (f", значим с обратен знак в {opp}" if opp else "") + ".")
        one = "," not in str(w["изключени"])
        these, them = ("тази медия", "нея") if one else ("тези медии", "тях")
        if same == len(per) and opp == 0 and per_e is False:
            parts.append(f"Неустойчивостта на ефекта на интензитета по периоди идва до голяма степен от {these}: без {them} "
                         "„умерен интензитет“ е по-силен и има един и същ знак във всеки период.")
        if bool(w["E* при λ_E = 0 на ръба на мрежата"]):
            parts.append(f"И без {them} при λ_E = 0 оптимумът по E е на ръба на мрежата: вътрешният оптимум идва от зададената λ.")
    return " ".join(parts) + " "


def _c2_pairs_note(src: "Sources", alpha: float) -> str:
    """C2 без съмнителните двойки уеб ↔ YouTube (проверката след пилота)."""
    t = src.t2("C2", f"В2_C2_{_slug('Оптимум без съмнителните двойки')}.csv")
    if t is None or len(t) < 4:
        return ""
    r = t.set_index("извадка")
    base, both = r.iloc[0], r.loc["без двете групи"]
    n_lex = src.m2("C2", "двойки с толкова общи думи, колкото случайни (критерий от A2)")
    n_dat = src.m2("C2", "двойки с различни дати (критерий от A2)")
    parts = [f"Двойките на C2 са свързаните двойки на A2. По критериите от проверката на A2 {_f(n_lex)} от {_f(base['двойки'])} "
             f"({n_lex / base['двойки']:.1%}) имат толкова общи думи, колкото случайни двойки, а {_f(n_dat)} – различни дати "
             f"в двете заглавия. Без тях ({_f(both['двойки'])} двойки, E, Δ и A от целия модел): β(E) {base['B E']:+.3f} → "
             f"{both['B E']:+.3f}, β(E²) {base['B E²']:+.4f} (p (HC3) {base['Sig. (HC3) E²']:.3f}) → {both['B E²']:+.4f} "
             f"(p {both['Sig. (HC3) E²']:.3f}), R² {base['R Square']:.4f} → {both['R Square']:.4f}; E* {base['оптимален E']:.2f} → "
             f"{both['оптимален E']:.2f} ({100 * base['персентил на E*']:.0f}-и → {100 * both['персентил на E*']:.0f}-и персентил), "
             f"Δ* {base['оптимален Δ']:.2f} → {both['оптимален Δ']:.2f}; зададената кривина по E "
             f"{base['дял на зададената кривина по E']:.0%} → {both['дял на зададената кривина по E']:.0%}."]
    if (base["Sig. (HC3) E²"] < alpha) != (both["Sig. (HC3) E²"] < alpha):
        parts.append("Значимостта на кривината по E се сменя: изводът за нея зависи от съмнителните двойки.")
    if "само двойките с толкова общи думи, колкото случайни" in r.index:
        s = r.loc["само двойките с толкова общи думи, колкото случайни"]
        if s["Sig. (HC3) E"] >= alpha:
            parts.append(f"Самите съмнителни двойки нямат значима връзка с E (β {s['B E']:+.3f}, p {s['Sig. (HC3) E']:.2f}): "
                         "те разреждат връзката, както се очаква при грешно свързани двойки.")
    if "само идентични заглавия" in r.index:
        s = r.loc["само идентични заглавия"]
        parts.append(f"Само при идентичните заглавия ({_f(s['двойки'])}) E* е {s['оптимален E']:.2f}, R² {s['R Square']:.4f}.")
    edge = bool(both["E* при λ_E = 0 на ръба на мрежата"])
    same_side = np.sign(base["оптимален Δ"]) == np.sign(both["оптимален Δ"])
    parts.append(("Посоката на извода се запазва (умерен интензитет, дисонанс под средния)" if same_side else
                  "Знакът на Δ* се сменя") + ("; при λ_E = 0 оптимумът остава на ръба на мрежата, т.е. вътрешният "
                                              "оптимум по E продължава да идва от зададената λ." if edge else "."))
    return " ".join(parts) + " "


def _e3_period_note(src: "Sources", suf: str) -> str:
    """Обърнатото U по четвъртини от периода в E3 (проверката след пилота)."""
    t = src.t2("E3", f"В2_E3_{_slug('Обърнато U по четвъртини от периода' + suf)}.csv")
    if t is None or not len(t):
        return ""
    t["обърнато U (съдържателно)"] = t["обърнато U (съдържателно)"].astype(bool)
    comp = "трудност (съставен)"
    parts = []
    lix = t[t["индекс"] == "t_lix"]
    if len(lix):
        parts.append(f"По четвъртини от периода: при t_lix съдържателно обърнато U има в {int(lix['обърнато U (съдържателно)'].sum())} "
                     f"от {len(lix)} четвъртини.")
    c = t[t["индекс"] == comp]
    if len(c):
        hits = c.loc[c["обърнато U (съдържателно)"], "четвъртина"].astype(int).tolist()
        parts.append(f"При съставния индекс за трудност β₂ < 0 е в {int((c['β₂'] < 0).sum())} от {len(c)} четвъртини, а "
                     f"съдържателно обърнато U (ΔR² ≥ 0,001 и връх в обхвата) – в {len(hits)}"
                     + (f" (четвъртин{'а' if len(hits) == 1 else 'и'} {' и '.join(map(str, hits))})" if hits else "")
                     + f"; ΔR² по четвъртини: "
                     + ", ".join(f"{r['ΔR²']:.4f}" for _, r in c.iterrows()) + ".")
        if 0 < len(hits) < len(c):
            parts.append("Вдлъбнатостта е устойчива, а съдържателното обърнато U – не: за целия период ΔR² е малко над прага, "
                         "а в отделните подпериоди е под него или върхът е извън обхвата.")
        d = c["ΔR²"].to_numpy()
        if len(d) >= 3 and (np.all(np.diff(d) < 0) or np.all(np.diff(d) > 0)):
            parts.append("Кривината " + ("отслабва" if d[-1] < d[0] else "се засилва") + " с времето.")
    other = t[~t["индекс"].isin(["t_lix", comp]) & t["обърнато U (съдържателно)"]]
    if len(other):
        parts.append("Други индекси със съдържателно обърнато U в отделни четвъртини: "
                     + ", ".join(f"{i} (четвъртин{'а' if len(g) == 1 else 'и'} {' и '.join(map(str, g['четвъртина'].astype(int)))})"
                                 for i, g in other.groupby("индекс")) + ".")
    return " ".join(parts) + " "


def _e3_index_note(src: "Sources", e: str, suf: str) -> str:
    """Обърнатото U по индекс в E3: възпроизвеждане на вариант 1 и какво казва редът (само от основните таблици)."""
    t1 = src.t1(e, "обърнато-u_по_индекс.csv")
    t2 = src.t2("E3", f"В2_E3_{_slug('Обърнато U по индекс' + suf)}.csv")
    if t1 is None or t2 is None or not len(t2):
        return ""
    a, b = t1.set_index("индекс"), t2.set_index("индекс")
    common = [i for i in a.index if i in b.index]
    a, b = a.loc[common], b.loc[common]
    flags = (("връх в обхвата", "връх в обхвата (5–95 персентил)"), ("обърнато-U (формално)", "обърнато U (формално)"),
             ("обърнато-U (съдържателно)", "обърнато U (съдържателно)"))
    same_flags = int(np.all([a[x].astype(bool).to_numpy() == b[y].astype(bool).to_numpy() for x, y in flags], axis=0).sum())
    same_b = int(np.isclose(a["β₂"], b["β₂"], rtol=1e-3, atol=1e-6).sum())
    same_d = int(np.isclose(a["ΔR² (квадратичен − линеен)"], b["ΔR²"], rtol=1e-3, atol=1e-6).sum())
    parts = [f"Таблицата „Обърнато U по индекс“ възпроизвежда вариант 1: β₂ при {same_b}, ΔR² при {same_d} и трите "
             f"флага (връх в обхвата, формално, съдържателно) при {same_flags} от {len(common)} индекса."]
    sub = b[b["обърнато U (съдържателно)"].astype(bool)]
    main = "t_lix"
    if len(sub) and main not in sub.index:
        parts.append(f"Редът се отнася до {main} – единствения индекс в основния модел. Съдържателно обърнато U "
                     f"(ΔR² над 0,001 и връх в обхвата) има при: "
                     + ", ".join(f"{i} (ΔR² {r['ΔR²']:.4f})" for i, r in sub.iterrows())
                     + ". Това важи и за двата варианта. Конструктът „когнитивна трудност“ не минава критерия за валидност "
                       "(S1), затова съставният индекс се цитира със състава си.")
    single = b[[not str(i).startswith("трудност") for i in b.index]]
    if len(single):
        top = single["ΔR²"].idxmax()
        r = single.loc[top]
        if r["β₂"] < 0 and not bool(r["обърнато U (съдържателно)"]):
            parts.append(f"Най-голяма кривина сред отделните индекси има {top} (ΔR² {r['ΔR²']:.4f}, β₂ < 0), но "
                         + ("върхът ѝ е извън обхвата 5–95 персентил: в обхвата връзката е вдлъбната и монотонна, "
                            "а не обърнато U." if not bool(r["връх в обхвата (5–95 персентил)"])
                            else "ΔR² е под прага.")
                         + (" Обърнатото U е свойство на съставния индекс, не на този индекс."
                            if any(str(i).startswith("трудност") for i in sub.index) else ""))
    if main in b.index:
        r = b.loc[main]
        if r["ΔR²"] > 0.001 and r["β₂"] > 0:
            parts.append(f"При {main} ΔR² = {r['ΔR²']:.4f} е над прага, но β₂ > 0"
                         + (" и върхът е извън обхвата: кривината е изпъкнала и монотонна, не U."
                            if not bool(r["връх в обхвата (5–95 персентил)"]) else ": кривината е U, не обърнато U."))
    return " ".join(parts) + " "


V1_PERMUTATIONS = 1000   # вариант 1, `_negativity_asymmetry`: permutation_test(..., n_permutations=1000)


def _e4_asym_note(src: "Sources", e: str, t1) -> str:
    """Асиметрията на негативността: прагът на p във вариант 1 и асиметрията вътре в медиите (проверката след пилота)."""
    parts = []
    if t1 is not None and "p" in t1.columns and t1["p"].notna().any():
        p1 = float(t1["p"].dropna().iloc[-1])
        floor = 1 / (V1_PERMUTATIONS + 1)
        if np.isclose(p1, floor, rtol=1e-3):
            parts.append(f"p на вариант 1 ({p1:.6f}) е 1/({V1_PERMUTATIONS} + 1) – най-малката стойност, която дава "
                         f"пермутационен тест с {V1_PERMUTATIONS} пермутации: никоя пермутация не достига наблюдаваната "
                         "стойност, т.е. p ≤ 0,001. Тестът е за разликата в средните, върху подизвадка до 20 000 заглавия на "
                         "група (`permutation_test`, `PERMUTATION_LIMIT`); δ до него е върху всички редове. p на вариант 2 "
                         "е на самата δ (Mann-Whitney).")
    k = lambda m: src.m2(e, f"асиметрия вътре в медиите: {m}")
    n_out = k("медии")
    if np.isfinite(n_out):
        parts.append(f"Вътре в медиите (платформа × медия, по поне 30 заглавия във всяка група; целта вече е изчистена "
                     f"от средното на медията): претеглена δ {k('δ, претеглена средна'):+.4f} срещу обединена "
                     f"{src.m2(e, 'асиметрия негативност (δ)'):+.4f}; знакът на обединената е при "
                     f"{_f(k('медии със знака на обединената δ'))} от {_f(n_out)} медии; значими след BH – "
                     f"{_f(k('значими (BH) със знака на обединената'))} с този знак и "
                     f"{_f(k('значими (BH) с обратен знак'))} с обратния; Wilcoxon върху δ по медии "
                     f"p = {k('Wilcoxon върху δ по медии (p)'):.3f}.")
    if e == "E4":
        fb, yt = src.m2("E4 · facebook", "асиметрия негативност (δ)"), src.m2("E4 · youtube", "асиметрия негативност (δ)")
        if np.isfinite(fb) and np.isfinite(yt) and np.sign(fb) != np.sign(yt):
            parts.append(f"Обединената δ смесва платформи с противоположен знак (Facebook {fb:+.4f}, YouTube {yt:+.4f}) "
                         "и не описва обща асиметрия; това важи и за двата варианта.")
    return " ".join(parts) + " " if parts else ""


def _a2_null_note(src: "Sources", thr: float, n_pairs: float) -> str:
    """Двете мерки за близост в A2 спрямо случайни двойки (проверката след пилота)."""
    nt = src.t2("A2", f"В2_A2_{_slug('Нулево разпределение на двете мерки')}.csv")
    if nt is None or not len(nt):
        return ""
    s = nt[nt["нулево разпределение"] == "в същата медия"].set_index("мярка")
    pc, ge = f"прагът {thr} е персентил", f"дял ≥ {thr}"
    parts = []
    rep = src.m2("A2", "двойки, при които ембедингите на вариант 1 се възпроизвеждат")
    if np.isfinite(rep):
        parts.append(f"Ембедингите на вариант 1 от кеша му дават неговата близост (до 4 знака) при {_f(rep)} от {_f(n_pairs)} двойки.")
    e, t = s.loc["ембединги"], s.loc["TF-IDF"]
    parts.append(f"Спрямо случайни двойки заглавия от същата медия двете мерки са на различни скали: медиана "
                 f"{e['квантил 0.5']:.2f} при ембедингите и {t['квантил 0.5']:.2f} при TF-IDF ({t['дял = 0']:.1%} от "
                 f"случайните двойки нямат обща дума). Прагът {thr} е {100 * e[pc]:.1f}-и персентил при ембедингите "
                 f"({e[ge]:.2%} от случайните двойки го достигат) и {100 * t[pc]:.1f}-и при TF-IDF ({t[ge]:.2%}). "
                 "Еднаквото число не е еднакъв праг и средните на двете мерки не се сравняват пряко.")
    sc = src.t2("A2", f"В2_A2_{_slug('Двете мерки на обща скала')}.csv")
    if sc is not None and len(sc):
        r = sc.set_index("двойки").loc["неидентични"]
        e99, t99_, e999, t999 = (r["над 0.99 персентил: ембединги"], r["над 0.99 персентил: TF-IDF"],
                                 r["над 0.999 персентил: ембединги"], r["над 0.999 персентил: TF-IDF"])
        parts.append(f"На обща скала (персентилът на всяка двойка сред случайните двойки за своята мярка) над 99-ия персентил "
                     f"са {e99:.1%} от неидентичните двойки по ембедингите и {t99_:.1%} по TF-IDF, над 99,9-ия – "
                     f"{e999:.1%} и {t999:.1%}; по-висок персентил по TF-IDF имат {r['по-висок персентил по TF-IDF']:.1%}, "
                     f"по ембедингите – {r['по-висок персентил по ембедингите']:.1%}.")
        if t99_ >= e99 and t999 >= e999:
            parts.append("Спрямо случайните двойки TF-IDF отделя свързаните двойки поне толкова добре, колкото ембедингите, "
                         "въпреки че двойките са подбрани по ембединги: „по-ниска“ в реда важи само за суровите стойности, "
                         "не за това колко добре мярката разграничава свързаните от случайните двойки.")
        else:
            parts.append("Спрямо случайните двойки TF-IDF отделя свързаните двойки по-слабо от ембедингите.")
    bands = src.t2("A2", f"В2_A2_{_slug('Двойки без повече общи думи от случайни, по близост по ембединги')}.csv")
    n, share = src.m2("A2", "неидентични двойки без повече общи думи от случайни"), \
        src.m2("A2", "неидентични двойки без повече общи думи от случайни (дял)")
    t99 = src.m2("A2", "99-и персентил на нулевото (TF-IDF)")
    if np.isfinite(n) and bands is not None and len(bands):
        parts.append(f"{_f(n)} неидентични двойки ({share:.1%}) нямат повече общи думи от случайни (TF-IDF под 99-ия "
                     f"персентил на нулевото, {t99:.3f}). Делът по близост по ембединги: "
                     + "; ".join(f"{r['близост по ембединги']} – {r['дял']:.0%} от {int(r['неидентични двойки'])}"
                                 for _, r in bands.iterrows()) + ".")
        first, last = bands["дял"].iloc[0], bands["дял"].iloc[-1]
        if first > 2 * last:
            parts.append("Те са съсредоточени близо до прага на ембедингите, където свързването е най-несигурно.")
    by = src.t2("A2", f"В2_A2_{_slug('Двойки без повече общи думи от случайни, по медии')}.csv")
    if by is not None and len(by) > 1:
        by = by.sort_values("дял", ascending=False)
        parts.append("По медии делът е от " + ", ".join(f"{r['медия']} {r['дял']:.0%}" for _, r in by.head(4).iterrows())
                     + f" до {by.iloc[-1]['медия']} {by.iloc[-1]['дял']:.1%}.")
    dt = src.t2("A2", f"В2_A2_{_slug('Двойки с различни дати в двете заглавия')}.csv")
    nd = src.m2("A2", "двойки с различни дати в двете заглавия")
    if np.isfinite(nd) and nd > 0 and dt is not None:
        top = dt.sort_values("различни дати", ascending=False).iloc[0]
        parts.append(f"{_f(nd)} двойки имат дата и в двете заглавия, но различна (най-много: {top['медия']} – "
                     f"{int(top['различни дати'])} от {int(top['дата в двете заглавия'])} с дата; средна близост по "
                     f"ембедингите {top['средна близост по ембединги при различни дати']:.2f}). При такива двойки ембедингите "
                     "улавят по-скоро шаблона на заглавието, отколкото съдържанието.")
    parts.append("Двойките не се свързват наново и числата на вариант 1 не се поправят; тези двойки влизат във всички "
                 "изводи на вариант 1, които стъпват на свързаните двойки.")
    return " ".join(parts) + " "


def _e2_flex_note(src: "Sources", e: str, t1) -> str:
    """Приносът на модалностите при различна гъвкавост на модела в E2 (проверката след пилота)."""
    suf = e[len("E2"):]
    r2 = src.t2("E2", f"В2_E2_{_slug('R² по модалности при различна гъвкавост на модела' + suf)}.csv")
    sm_ = src.t2("E2", f"В2_E2_{_slug('Прираст от съчетаването при различна гъвкавост на модела' + suf)}.csv")
    if r2 is None or sm_ is None or not len(sm_):
        return ""
    d6 = [c for c in r2.columns if "настройките на вариант 1" in c][0]
    parts = []
    # 1) възпроизвежда ли градиентното усилване на вариант 1 неговите числа (таблиците му са закръглени до 4 знака)
    if t1 is not None:
        pairs = [(src.m1(e, "R² (пълен)"), float(r2.loc[r2["модел"] == "пълен", d6].iloc[0]))]
        for kind, col in (("само тази група", "R² (само тази група)"), ("без тази група", "R² (без тази група)")):
            mine = r2[r2["модел"] == kind].set_index("модалност")[d6]
            ref = t1.set_index("модалност")[col]
            pairs += [(float(ref[m]), float(mine[m])) for m in mine.index if m in ref.index and np.isfinite(ref[m])]
        same = sum(1 for a, b in pairs if np.isfinite(a) and round(a, 4) == round(b, 4))
        parts.append(f"Градиентното усилване с настройките на вариант 1 върху данните на вариант 2 възпроизвежда "
                     f"{same} от {len(pairs)} стойности на R² от вариант 1 (пълен модел, само групата, без групата): "
                     "данните са същите, различава се моделът.")
    # 2) прирастът и най-добрата модалност при всеки модел
    short = {"линеен": "линеен", "адитивен (децилни интервали)": "децили",
             "градиентно усилване, дълбочина 1": "дълбочина 1", "градиентно усилване, дълбочина 2": "дълбочина 2"}
    lab = lambda k: short.get(k, "дълбочина 6 (вариант 1)")
    parts.append("Относителен прираст от съчетаването над най-добрата единична модалност: "
                 + "; ".join(f"{lab(r['модел'])} {r['относителен прираст']:.0%} ({r['най-добра единична модалност']})"
                             for _, r in sm_.iterrows()) + ".")
    pos = int((sm_["прираст ΔR²"] > 0).sum())
    rel = sm_["относителен прираст"]
    if pos == len(sm_):
        parts.append(f"Прирастът е положителен при всички {len(sm_)} модела, но размерът му зависи от модела "
                     f"(от {rel.min():.0%} до {rel.max():.0%}); затова относителният прираст на двата варианта не се сравнява.")
    else:
        parts.append(f"Прирастът е положителен при {pos} от {len(sm_)} модела.")
    bests = sm_["най-добра единична модалност"]
    ref_best = bests.iloc[-1]
    other = [lab(k) for k, b in zip(sm_["модел"], bests) if b != ref_best]
    if other:
        parts.append(f"Най-добрата единична модалност е {ref_best} само при "
                     + ", ".join(lab(k) for k, b in zip(sm_["модел"], bests) if b == ref_best)
                     + f"; при {', '.join(other)} е {', '.join(sorted(set(bests[bests != ref_best])))}.")
    # 3) подредбата по уникален принос: линеен модел срещу градиентното усилване на вариант 1
    order = sm_.set_index("модел")["подредба по уникален принос"]
    lin, gb = order.get("линеен", ""), order.iloc[-1]
    if isinstance(lin, str) and isinstance(gb, str) and lin and gb and lin != gb:
        parts.append(f"Подредбата по уникален принос се различава: линеен модел {lin}; градиентно усилване {gb}.")
    return " ".join(parts) + " "


def _e2_ranking_note(src: "Sources", e: str, t1, best1: str, best2: str) -> str:
    """Обяснение, когато най-добрата единична модалност в E2 е различна (проверката след пилота)."""
    parts = []
    if t1 is not None and {"модалност", "R² (само тази група)", "95% ДИ"} <= set(t1.columns):
        r = t1.set_index("модалност")
        if best1 in r.index and best2 in r.index:
            a, b = r.loc[best1], r.loc[best2]
            parts.append(f"Във вариант 1 двете са почти равни: {best1} {_f(a['R² (само тази група)'])} {a['95% ДИ']}, "
                         f"{best2} {_f(b['R² (само тази група)'])} {b['95% ДИ']}; интервалите се застъпват, "
                         "а сдвоен тест на разликата вариант 1 няма.")
    d, lo, hi = (src.m2(e, k) for k in ("ΔR² първа − втора единична модалност",
                                         "ΔR² първа − втора: 95% ДИ долна", "ΔR² първа − втора: 95% ДИ горна"))
    second = src.s2(e, "втора единична модалност")
    if np.isfinite(d):
        sig = "интервалът не съдържа 0" if (lo > 0 or hi < 0) else "интервалът съдържа 0"
        parts.append(f"Във вариант 2 (линеен модел) {best2} е пред {second} с ΔR² = {_f(d)}, "
                     f"95% ДИ [{_f(lo)}; {_f(hi)}] (блоков бутстрап по седмици; {sig}).")
    suf = e[len("E2"):]
    flex = src.t2("E2", f"В2_E2_{_slug('Гъвкавост на модела: разлика текст − изображение' + suf)}.csv")
    if flex is not None and len(flex):
        f = flex.set_index("модел")
        both = f[f["ΔR² текст − изображение"].notna()]
        img_sig = [m for m in both.index if both.loc[m, "95% ДИ горна"] < 0]
        txt_sig = [m for m in both.index if both.loc[m, "95% ДИ долна"] > 0]
        tied = [m for m in both.index if m not in img_sig and m not in txt_sig]
        lin, inter = "линеен", "+ квадрати и взаимодействия"
        best_txt = f["текст"].max()
        if lin in f.index and inter in f.index and np.isfinite(f.loc[inter, "изображение"]):
            parts.append(f"Изображението печели най-много от взаимодействията между признаците си: R² "
                         f"{_f(f.loc[lin, 'изображение'])} → {_f(f.loc[inter, 'изображение'])} (най-добрият текстов "
                         f"модел в проверката: {_f(best_txt)}).")
        parts.append(f"От {len(both)} сравними модела текстът е пред изображението с интервал без 0 при "
                     f"{len(txt_sig)}, изображението – при {len(img_sig)}"
                     + (f"; без различима разлика: {', '.join(tied)}." if tied else "."))
        if img_sig:
            parts.append("Подредбата зависи от това колко нелинейност улавя моделът; изводът „по-силна "
                         "единична модалност“ не е устойчив.")
        else:
            parts.append("Изводът на вариант 1, че изображението е по-силната единична модалност, не се потвърждава; "
                         "най-точно е „текстът и изображението са съпоставими“, с лек превес на текста в линейните модели.")
    return (" ".join(parts) + " ") if parts else ""

# Когато изводът стъпва на няколко реда (конструкти, двойки, признаци), посоката се
# приема за същата, ако знаците съвпадат при поне този дял от редовете. Точният брой
# съвпадения стои в бележката към реда.
SHARE = 0.8


# ----------------------------------------------------------------------------
def build_rows(src: Sources, chk: "Sources | None" = None) -> list[dict]:
    rows = []
    alpha = src.cfg.alpha

    # ---- E4: асиметрия на негативността --------------------------------------
    for suf, name in CUTS:
        a, b = src.m1("E4" + suf, "асиметрия негативност (δ)"), src.m2("E4" + suf, "асиметрия негативност (δ)")
        p2 = src.m2("E4" + suf, "асиметрия негативност (p)")
        sig = None if not np.isfinite(p2) else bool(p2 < alpha)     # във вариант 1 p = 0,001 и в трите разреза
        rows.append(_row(f"Асиметрия на негативността ({name})", "E4",
                         "Cliff's δ, пермутационен тест", f"δ = {_f(a)}; p = 0.001",
                         "Mann-Whitney U, δ = 2U₁/(n₁n₂) − 1", f"δ = {_f(b)}; p = {_f(p2)}",
                         _same_sign(a, b), _close(a, b, rel=0.001, abs_=1e-6), sig,
                         "Същата статистика, записана по друг начин.",
                         check_note=_cn(chk, _e4_asym_note, "E4" + suf,
                                        src.t1("E4" + suf, "асиметрия_на_негативността.csv"))))
    a, b = src.m1("E4", "най-силна абсолютна корелация"), src.m2("E4", "най-силна абсолютна корелация")
    s1, s2 = src.m1("E4", "значими сигнали"), src.m2("E4", "значими сигнали")
    rows.append(_row("Сигналите са слабо свързани с вниманието (най-силната връзка)", "E4",
                     "Spearman ρ, Benjamini-Hochberg", f"|ρ| = {_f(a)}; значими {_f(s1)} от {_f(src.m1('E4', 'проверени сигнали'))}",
                     "r на Pearson (проста регресия), Benjamini-Hochberg",
                     f"|r| = {_f(b)} ({src.s2('E4', 'най-силен сигнал') or 'няма'}); значими {_f(s2)} от {_f(src.m2('E4', 'проверени сигнали'))}",
                     None if not np.isfinite(b) else bool((a < 0.1) == (b < 0.1)), _close(a, b, rel=0.5, abs_=0.02),
                     None if not np.isfinite(s2) else bool(s1 == s2),
                     "Посоката тук е „под 0,1“: и двете мерки показват слаба връзка. ρ и r не са едно и също число. ",
                     check_note=_cn(chk, _e4_signal_note, alpha)))

    # ---- E3: обърнато U --------------------------------------------------------
    for suf, name in CUTS:
        e = "E3" + suf
        d1, d2 = src.m1(e, "ΔR²"), src.m2(e, "ΔR²")
        b1, b2 = src.m1(e, "β₂ (квадратичен член)"), src.m2(e, "β₂ (квадратичен член)")
        p1, p2 = src.m1(e, "p (β₂)"), src.m2(e, "p (β₂)")
        sig = None if not np.isfinite(p2) else bool((p1 < alpha) == (p2 < alpha))
        rows.append(_row(f"Няма съдържателно обърнато U при натоварването ({name})", "E3",
                         "Линеен срещу квадратичен модел (OLS)",
                         f"R² лин. {_f(src.m1(e, 'R² линеен'))}; кв. {_f(src.m1(e, 'R² квадратичен'))}; β₂ = {_f(b1)}; ΔR² = {_f(d1)}",
                         "Curve Estimation: линеен срещу квадратичен",
                         f"R² лин. {_f(src.m2(e, 'R² линеен'))}; кв. {_f(src.m2(e, 'R² квадратичен'))}; β₂ = {_f(b2)}; ΔR² = {_f(d2)}",
                         _same_sign(b1, b2), _close(d1, d2, rel=0.001, abs_=1e-9), sig,
                         "Същият модел; изводът се прави по ΔR² (праг 0,001), не по значимостта на β₂. ",
                         check_note=_cn(chk, _e3_index_note, e, suf) + _cn(chk, _e3_period_note, suf)
                         + _cn(chk, _e3_corr_note, suf)))

    # ---- S2: ескалация -----------------------------------------------------------
    t1, t2 = src.t1("S2", "обобщен_тренд_по_конструкти.csv"), src.t2("S2", "В2_S2_Обобщен_тренд_по_конструкти.csv")
    u1, d1 = src.m1("S2", "значими възходящи"), src.m1("S2", "значими низходящи")
    u2, d2 = src.m2("S2", "значими възходящи"), src.m2("S2", "значими низходящи")
    note, direction, magnitude = "", None, None
    if t1 is not None and t2 is not None:
        j = t1.merge(t2, on="конструкт", suffixes=(" в1", " в2"))
        a, b = j["промяна за година (SD) в1"], j["промяна за година (SD) в2"]
        same = int((np.sign(a) == np.sign(b)).sum())
        direction = bool(same >= SHARE * len(j))
        magnitude = bool((a - b).abs().max() <= 0.0005)       # таблицата на вариант 1 е закръглена до 4 знака
        sig_same = int((j["значимо в1"].astype(bool) == j["значимо в2"].astype(bool)).sum())
        note = (f"Знакът на наклона съвпада при {same} от {len(j)} конструкта; най-голяма разлика в наклона "
                f"{(a - b).abs().max():.4f} SD/год; значимостта съвпада при {sig_same} от {len(j)}. ")
    su1, su2 = src.m2("S2", "значими възходящи (сезонно изчистен ред)"), src.m2("S2", "значими низходящи (сезонно изчистен ред)")
    rows.append(_row("Няма обща ескалация: един възходящ и четири низходящи значими тренда (уеб)", "S2",
                     "Тренд по месеци, грешки Newey-West, BH", f"{_f(u1)} възходящ, {_f(d1)} низходящи от {_f(src.m1('S2', 'проверени конструкти'))}; {_f(src.m1('S2', 'месеци'))} месеца",
                     "Линеен тренд по месеци, класически грешки, BH",
                     f"{_f(u2)} възходящи, {_f(d2)} низходящи от {_f(src.m2('S2', 'проверени конструкти'))}; {_f(src.m2('S2', 'месеци'))} месеца",
                     direction, magnitude, None if not np.isfinite(u2) else bool(u1 == u2 and d1 == d2),
                     note + f"След сезонна декомпозиция: {_f(su1)} възходящи, {_f(su2)} низходящи. ",
                     check_note=_cn(chk, _s2_ar_note, t1, u1, d1) + _cn(chk, _s2_outlet_note)))

    # ---- S10: тренд вътре в оператора ---------------------------------------------
    t1, t2 = src.t1("S10", "оценки_с_фиксирани_ефекти.csv"), src.t2("S10", "В2_S10_Тест_върху_наклоните_по_оператори.csv")
    s1, s2 = src.m1("S10", "значими вътрешни трендове"), src.m2("S10", "значими вътрешни трендове")
    f1, f2 = src.m1("S10", "конструкти с обърнат знак"), src.m2("S10", "конструкти с обърнат знак")
    cnote_s10 = ""
    note, direction, magnitude = "", None, None
    if t1 is not None and t2 is not None:
        j = t1.merge(t2, on="конструкт")
        a, b = j["вътрешен β (SD/год)"], j["среден наклон по оператори (SD/год)"]
        same = int((np.sign(a) == np.sign(b)).sum())
        direction = bool(same >= SHARE * len(j))
        magnitude = bool(((a - b).abs() <= np.maximum(0.003, 0.5 * a.abs())).all())
        fl1 = set(j.loc[j["обръща знака_x"].astype(bool), "конструкт"]) if "обръща знака_x" in j else set()
        fl2 = set(j.loc[j["обръща знака_y"].astype(bool), "конструкт"]) if "обръща знака_y" in j else set()
        note = (f"Знакът на вътрешния наклон съвпада при {same} от {len(j)} конструкта; най-голяма разлика "
                f"{(a - b).abs().max():.4f} SD/год. Обърнат знак във вариант 1: {', '.join(sorted(fl1)) or 'няма'}; "
                f"във вариант 2: {', '.join(sorted(fl2)) or 'няма'}. ")
        cnote_s10 = _cn(chk, _s10_weight_note, fl1 ^ fl2, j)
    rows.append(_row("Вътре в оператора няма значими трендове (уеб)", "S10",
                     "Панелна регресия с фиксирани ефекти, клъстерирани грешки, BH",
                     f"{_f(s1)} значими; {_f(f1)} с обърнат знак; {_f(src.m1('S10', 'оператори'))} оператора, {_f(src.m1('S10', 'клетки'))} клетки",
                     "Наклон по оператор; Wilcoxon signed ranks върху наклоните, BH",
                     f"{_f(s2)} значими (t-тест: {_f(src.m2('S10', 'значими вътрешни трендове (втори тест)'))}); {_f(f2)} с обърнат знак; "
                     f"{_f(src.m2('S10', 'оператори'))} оператора, {_f(src.m2('S10', 'клетки'))} клетки",
                     direction, magnitude, None if not np.isfinite(s2) else bool(s1 == s2),
                     note + "Единицата на наблюдение във вариант 2 е операторът.", check_note=cnote_s10))

    # ---- S9: състав или поведение ---------------------------------------------------
    t1, t2 = src.t1("S9", "разлагане_на_тренда.csv"), src.t2("S9", "В2_S9_Разлагане_на_тренда.csv")
    fl1, fl2 = src.m1("S9", "конструкти с обърната посока"), src.m2("S9", "конструкти с обърната посока")
    dm1, dm2 = src.m1("S9", "конструкти с преобладаващ състав"), src.m2("S9", "конструкти с преобладаващ състав")
    note, direction, magnitude, significance = "", None, None, None
    if t1 is not None and t2 is not None:
        j = t1.merge(t2, on=["платформа", "конструкт"], suffixes=(" в1", " в2"))
        agree = {c: int((np.sign(j[c + " в1"]) == np.sign(j[c + " в2"])).sum())
                 for c in ("общ наклон (SD/год)", "поведенчески", "съставов")}
        gap = max(float((j[c + " в1"] - j[c + " в2"]).abs().max()) for c in agree)
        direction = bool(all(v >= SHARE * len(j) for v in agree.values()))
        magnitude = bool(gap <= 0.0005 and fl1 == fl2 and dm1 == dm2)     # таблицата на вариант 1 е закръглена до 4 знака
        sig1, sig2 = j["p (коригирано)"] < alpha, j["общият тренд е значим"].astype(bool)
        sig_same = int((sig1 == sig2).sum())
        significance = bool(sig_same == len(j))
        same_flag = int((j["съставът обръща посоката в1"].astype(bool) == j["съставът обръща посоката в2"].astype(bool)).sum())
        key = j[(j["платформа"] == "web") & (j["конструкт"] == "негативност")]
        note_key = ""
        if len(key):
            k = key.iloc[0]
            note_key = ("Водещият пример (негативност в уеб): във вариант 1 съставът "
                        + ("обръща" if bool(k["съставът обръща посоката в1"]) else "не обръща") + " посоката, във вариант 2 "
                        + ("също я обръща. " if bool(k["съставът обръща посоката в2"]) else "не я обръща. "))
        weak = src.m2("S9", "обърната посока при незначим общ тренд")
        note = (f"От {len(j)} двойки конструкт/платформа знакът съвпада: общ наклон {agree['общ наклон (SD/год)']}, "
                f"поведение {agree['поведенчески']}, състав {agree['съставов']}; най-голяма разлика в наклон {gap:.4f} SD/год. "
                f"Етикетът „обръща посоката“ съвпада при {same_flag} двойки; значимостта на общия тренд – при {sig_same} "
                f"(значими: {int(sig1.sum())} във вариант 1, {int(sig2.sum())} във вариант 2). " + note_key
                + f"При {_f(weak)} от обърнатите двойки общият тренд не е значим: там етикетът зависи от знака на число, близко до нула. ")
    cnote_s9 = ""
    if chk is not None and t1 is not None:
        ti = chk.t2("S9", "В2_S9_Индексно_разлагане.csv")
        if ti is not None:
            j2 = t1.merge(ti, on=["платформа", "конструкт"])
            key2 = j2[(j2["платформа"] == "web") & (j2["конструкт"] == "негативност")]
            cnote_s9 = (f"Индексен метод (използван в пилота; авторът не го приема за познат): "
                        f"{int(ti['съставът обръща посоката'].astype(bool).sum())} двойки с обърната посока, "
                        f"{int((ti['дял на структурните промени'] > 0.5).sum())} с преобладаващ състав. "
                        + _cn(chk, _s9_label_note, j2, key2.iloc[0] if len(key2) else None))
        if t2 is not None:
            cnote_s9 = (_cn(chk, _s9_sig_note, t1.merge(t2, on=["платформа", "конструкт"], suffixes=(" в1", " в2")), alpha)
                        + _cn(chk, _s9_interaction_note) + cnote_s9)
    rows.append(_row("Част от общите трендове идват от разместване на дяловете, не от промяна в писането", "S9",
                     "Наклони на общата серия и на двете насрещни серии, грешки Newey-West",
                     f"{_f(fl1)} с обърната посока; {_f(dm1)} с преобладаващ състав от {_f(src.m1('S9', 'проверени двойки'))}; разместване {_f(src.m1('S9', 'най-голямо разместване (пр. пункта)'), 2)} пр. п.",
                     "Линеен тренд върху същите три серии, класически грешки, BH",
                     f"{_f(fl2)} с обърната посока; {_f(dm2)} с преобладаващ състав от {_f(src.m2('S9', 'проверени двойки'))}; разместване {_f(src.m2('S9', 'най-голямо разместване (пр. пункта)'), 2)} пр. п.",
                     direction, magnitude, significance,
                     note + "Сериите и наклоните са същите величини като във вариант 1; различава се само преценката на значимостта.",
                     check_note=cnote_s9))

    # ---- E5: интерпретируеми коефициенти ----------------------------------------------
    for suf, name in CUTS:
        e = "E5" + suf
        r1, r2 = src.m1(e, "R² в рамките"), src.m2(e, "R² в рамките")
        st1, st2 = src.m1(e, "устойчиви коефициенти"), src.m2(e, "устойчиви коефициенти")
        ch1, ch2 = src.m1(e, "сменящи знак"), src.m2(e, "сменящи знак")
        folder = "E5" + suf
        l1, l2 = src.t1(folder, "стълбица_от_спецификации.csv"), src.t2("E5", f"В2_E5_Стълбица_от_спецификации{suf.replace(' · ', '_')}.csv")
        note, direction = "", None if not np.isfinite(r2) else True
        if l1 is not None and l2 is not None:
            j = l1.merge(l2, on="признак", suffixes=(" в1", " в2"))
            a, b = j["β · + оператор×месец в1"], j["β · + оператор×месец в2"]
            direction = bool((np.sign(a) == np.sign(b)).sum() >= SHARE * len(l1))
            note = (f"Същите {len(j)} от {len(l1)} водещи признака; най-голяма разлика в β {(a - b).abs().max():.4f} "
                    "(таблицата на вариант 1 е закръглена до 4 знака). ")
        tw = src.m2(e, "значими при тест върху операторите (от 15)")
        rows.append(_row(f"Коефициентите са устойчиви при контрол за медията и месеца ({name})", "E5",
                         "Фиксирани ефекти по клетки, клъстерирани грешки",
                         f"R² в рамките {_f(r1)}; устойчиви {_f(st1)} от 15; сменят знак {_f(ch1)}; клетки {_f(src.m1(e, 'погълнати клетки'))}; n = {_f(src.m1(e, 'наблюдения'))}",
                         "Регресия върху отклоненията от груповите средни",
                         f"R² в рамките {_f(r2)}; устойчиви {_f(st2)} от 15; сменят знак {_f(ch2)}; клетки {_f(src.m2(e, 'погълнати клетки'))}; n = {_f(src.m2(e, 'наблюдения'))}",
                         direction, None if not np.isfinite(r2) else bool(_close(r1, r2, rel=0.001, abs_=6e-5) and st1 == st2), None,
                         note + f"Значимост: класическите грешки не са сравними с клъстерираните; при теста върху операторите значими са {_f(tw)} от 15. ",
                         check_note=_cn(chk, _e5_cluster_note, suf, l1, alpha) + _cn(chk, _e5_pivot_note, "E5" + suf, suf)))

    # ---- C2: функция на когнитивния капитал ----------------------------------------------
    e1, e2 = src.m1("C2", "оптимален E"), src.m2("C2", "оптимален E")
    d1, d2 = src.m1("C2", "оптимален Δ"), src.m2("C2", "оптимален Δ")
    r1, r2 = src.m1("C2", "R² на A(E, Δ)"), src.m2("C2", "R² на A(E, Δ)")
    direction = None if not np.isfinite(e2) else bool(_same_sign(e1, e2) and _same_sign(d1, d2))
    rows.append(_row("Оптимумът е при умерен интензитет и дисонанс под средния", "C2",
                     "Квадратична повърхност A(E, Δ), OLS с грешки HC3",
                     f"E* = {_f(e1)}; Δ* = {_f(d1)}; R² = {_f(r1)}; {_f(src.m1('C2', 'двойки'))} двойки",
                     "Множествена регресия с квадрати и взаимодействие",
                     f"E* = {_f(e2)}; Δ* = {_f(d2)}; R² = {_f(r2)}; {_f(src.m2('C2', 'двойки'))} двойки",
                     direction, None if direction is None else bool(_close(e1, e2, rel=0.001) and _close(d1, d2, rel=0.001) and _close(r1, r2, rel=0.001)),
                     None, "Същите коефициенти и същият оптимум; различават се само стандартните грешки (класически срещу HC3). ",
                     check_note=_cn(chk, _c2_optimum_note, alpha) + _cn(chk, _c2_pairs_note, alpha)
                     + _cn(chk, _c2_hetero_note, alpha)))

    # ---- E1: предсказване ---------------------------------------------------------------------
    for suf, name in CUTS:
        e = "E1" + suf
        r1, r2 = src.m1(e, "R² (пълен модел)"), src.m2(e, "R² (пълен модел)")
        rs = src.m2(e, "R² (стъпкова регресия)")
        rho1, rho2 = src.m1(e, "Spearman ρ"), src.m2(e, "r (прогноза ↔ наблюдавано)")
        share = r2 / r1 if np.isfinite(r1) and np.isfinite(r2) and r1 else np.nan
        rows.append(_row(f"Вниманието е предсказуемо в ограничена степен ({name})", "E1",
                         "Градиентно усилване, времево разделяне",
                         f"R² = {_f(r1)}; ρ = {_f(rho1)}; обучение {_f(src.m1(e, 'n (обучение)'))}, тест {_f(src.m1(e, 'n (тест)'))}",
                         "Множествена и стъпкова регресия, същото разделяне",
                         f"R² = {_f(r2)} (стъпкова {_f(rs)}); r между прогнозата и наблюдаваното {_f(rho2)}; обучение {_f(src.m2(e, 'n (обучение)'))}, тест {_f(src.m2(e, 'n (тест)'))}",
                         None if not np.isfinite(r2) else bool(r2 > 0), _close(r1, r2, rel=0.10), None,
                         (f"Линейният модел достига {share:.0%} от R² на градиентното усилване. " if np.isfinite(share) else "")
                         + "Посоката е „положителен R² върху периода за проверка“. Очаквана разлика (т. 6.2 на заданието). ",
                         check_note=_cn(chk, _e1_gap_note, e, r1, r2) + _cn(chk, _e1_time_note, e, e[len("E1"):])))

    # ---- E2: модалности ---------------------------------------------------------------------------
    for suf, name in CUTS:
        e = "E2" + suf
        b1, b2 = src.m1(e, "R² (най-добра единична модалност)"), src.m2(e, "R² (най-добра единична модалност)")
        g1, g2 = src.m1(e, "ΔR² мултимодалност"), src.m2(e, "ΔR² мултимодалност")
        best2 = src.s2(e, "най-добра единична модалност") or "няма"
        folder = "E2" + suf
        t1 = src.t1(folder, "аблация_по_модалност.csv")
        best1 = "няма"
        if t1 is not None and t1["R² (само тази група)"].notna().any():
            best1 = str(t1.loc[t1["R² (само тази група)"].idxmax(), "модалност"])
        direction = None if not np.isfinite(g2) else bool((g1 > 0) == (g2 > 0))
        rel1 = g1 / b1 if b1 else np.nan
        rel2 = g2 / b2 if np.isfinite(b2) and b2 else np.nan
        rows.append(_row(f"Съчетаването на модалностите добавя стойност над най-добрата единична ({name})", "E2",
                         "Аблация с градиентно усилване",
                         f"най-добра: {best1}, R² = {_f(b1)}; прираст {_f(g1)} ({rel1:.0%} над нея)",
                         "Регресия на блокове",
                         f"най-добра: {best2}, R² = {_f(b2)}; прираст {_f(g2)}" + (f" ({rel2:.0%} над нея)" if np.isfinite(rel2) else ""),
                         direction, _close(g1, g2, rel=0.25), None,
                         ("Най-добрата единична модалност е същата. " if best1 == best2 else
                          f"Най-добрата единична модалност е различна ({best1} срещу {best2}). ")
                         + "Размерът на прираста зависи от метода (т. 6.2 на заданието).",
                         check_note=(_cn(chk, _e2_ranking_note, e, t1, best1, best2) if best1 != best2 else "")
                         + _cn(chk, _e2_flex_note, e, t1) + _cn(chk, _e2_time_note, e)))

    # ---- A2: ембединги и TF-IDF -------------------------------------------------------------------
    n1, n2 = src.m1("A2", "свързани двойки"), src.m2("A2", "свързани двойки")
    s1, s2 = src.m1("A2", "средна близост"), src.m2("A2", "средна близост")
    rows.append(_row("Свързаните двойки уеб ↔ YouTube и близостта им по смисъл", "A2",
                     "Ембединги", f"{_f(n1)} двойки; средна близост {_f(s1)}",
                     "Ембединги (готови колони от вариант 1)", f"{_f(n2)} двойки; средна близост {_f(s2)}",
                     None if not np.isfinite(n2) else True, _close(s1, s2, rel=1e-6), None,
                     "Двойките не се свързват наново.", carried=bool(np.isfinite(n2))))
    tf, r_all, r_diff = src.m2("A2", "средна близост TF-IDF"), src.m2("A2", "r (TF-IDF ↔ ембединги), всички двойки"), src.m2("A2", "r (TF-IDF ↔ ембединги), неидентични заглавия")
    thr = src.cfg.raw["tfidf"]["confirm_threshold"]
    conf, conf_d = src.m2("A2", f"дял потвърдени от TF-IDF (≥ {float(thr)})"), src.m2("A2", f"дял потвърдени от TF-IDF (≥ {float(thr)}), неидентични")
    rows.append(_row("Близостта по общи думи следва близостта по смисъл, но е по-ниска", "A2",
                     "Ембединги", f"средна близост {_f(s1)}",
                     "TF-IDF с косинусова близост върху същите двойки",
                     f"средна близост {_f(tf)}; r с ембедингите {_f(r_all)} (неидентични заглавия {_f(r_diff)}); над прага {thr}: {conf:.1%} (неидентични {conf_d:.1%})" if np.isfinite(tf) else "няма",
                     None if not np.isfinite(r_all) else bool(r_all > 0), None if not np.isfinite(tf) else bool(_close(s1, tf, rel=0.10)), None,
                     "По-ниската близост по TF-IDF е свойство на метода (перифразирани заглавия), не разминаване в извод.",
                     check_note=_cn(chk, _a2_null_note, float(thr), n2)))
    return rows


def build_comparison(cfg: Config, sample: bool = False) -> Path:
    src = Sources(cfg, sample)
    chk = CheckSources(cfg, sample)
    chk = chk if chk.available else None
    full = pd.DataFrame(build_rows(src, chk))
    table = full.drop(columns=[CHECK_COLUMN])
    out = src.out
    out.mkdir(parents=True, exist_ok=True)
    label = "ПРОБА върху извадка – числата на вариант 2 не се цитират" if sample else "пълно пускане"
    table.to_csv(out / "В2_сравнителна_таблица.csv", index=False, encoding="utf-8-sig")
    try:
        table.to_excel(out / "В2_сравнителна_таблица.xlsx", index=False, sheet_name="сравнение")
    except Exception:
        pass
    counts = table["оценка"].value_counts()
    md = [f"# {VARIANT} срещу вариант 1 – сравнителна таблица ({label})", "",
          f"Вариант 1: замразената батерия от {cfg.raw['v1']['frozen_battery']} (запис {cfg.raw['v1']['commit']}); "
          "числата му са прочетени от `метрики.csv` и не са преизчислявани. Числата на вариант 2 са само от "
          "методите в списъка на познатите методи.", "",
          "Обобщение: " + "; ".join(f"{k} – {v}" for k, v in counts.items()) + ".", "",
          to_markdown(table), ""]
    path = out / "В2_сравнителна_таблица.md"
    path.write_text("\n".join(md), encoding="utf-8")

    # обяснението на разликите от проверките – в отделен файл, в папката на проверките
    if chk is not None:
        notes = full.loc[full[CHECK_COLUMN].str.len() > 0, ["извод", "експеримент", "оценка", CHECK_COLUMN]]
        cdir = out / "проверки"
        cdir.mkdir(parents=True, exist_ok=True)
        notes.to_csv(cdir / "В2_обяснение_на_разликите.csv", index=False, encoding="utf-8-sig")
        text = [f"# {VARIANT} срещу вариант 1 – обяснение на разликите от проверките ({label})", "",
                "Тези бележки стъпват на методи извън списъка на познатите методи (градиентно усилване, "
                "клъстерирани грешки, бутстрап, HC3, AR(1) грешки, Spearman ρ, индексен метод). Те не са резултати на "
                "вариант 2 и не се цитират като такива.", ""]
        for _, r in notes.iterrows():
            text += [f"## {r['експеримент']} · {r['извод']}", "", f"Оценка в сравнителната таблица: {r['оценка']}.", "",
                     r[CHECK_COLUMN], ""]
        (cdir / "В2_обяснение_на_разликите.md").write_text("\n".join(text), encoding="utf-8")
    return path
