"""Фигура 5.4 и Фигура 5.5 на труда, съставени от прототипа.

    python -B -m dss.figures        -> dss/изходи/В2_DSS_Фигура_5_4.png и В2_DSS_Фигура_5_5.png

Фигура 5.4 показва архитектурата на системата и обхвата на прототипа; Фигура 5.5
показва обвивката, областта с π = 1 и четири примерни публикации, като всички
стойности се изчисляват с model.py и с dss/параметри.json.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from .model import DSS, PARAMS_FILE, Params, regions, share_pi  # noqa: E402

sys.dont_write_bytecode = True

BROWN, RED, GREY, DARK, FILL, PFILL = "#8B5A00", "#B03030", "#6B6B6B", "#1A1A1A", "#F6F4F0", "#F3ECE0"
plt.rcParams["font.family"] = "DejaVu Sans"   # както във фигурите на вариант 1

# ---------------- Фигура 5.4 ----------------
def fig54(path):
    W, H = 1825, 1295
    fig = plt.figure(figsize=(W / 150, H / 150), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    def box(x, y, w, h, text, style):
        if style == "have":
            ax.add_patch(Rectangle((x, y), w, h, fill=True, fc="white", ec=DARK, lw=2.6)); col = DARK
        elif style == "proto":
            ax.add_patch(Rectangle((x, y), w, h, fill=True, fc=PFILL, ec=BROWN, lw=2.6)); col = BROWN
        else:
            ax.add_patch(Rectangle((x, y), w, h, fill=True, fc=FILL, ec=BROWN, lw=2.2, ls=(0, (4, 2.5)))); col = BROWN
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12.5, color=col, linespacing=1.15)
    def arrow(x1, y1, x2, y2, color=GREY, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, ls=ls, mutation_scale=18))
    ax.text(912, 38, "ВХОД  ·  редакцията, преди публикуване", ha="center", va="center", fontsize=13.5, color=GREY, style="italic")
    box(100, 65, 505, 115, "проект на заглавието", "have")
    box(665, 65, 505, 115, "избрано изображение", "have")
    box(1230, 65, 505, 115, "платформа, час,\nнатовареност", "have")
    ax.add_patch(Rectangle((70, 245), 1685, 405, fill=False, ec="#DADADA", lw=2))
    box(100, 268, 783, 133, "извличане на седемте конструкта\nи на емоционалния интензитет E", "have")
    box(952, 268, 783, 133, "кросмодална съгласуваност\nи семантичен дисонанс Δ", "have")
    box(100, 490, 783, 133, "платформено-специфични\nкоефициенти (E5)", "have")
    box(952, 490, 783, 133, "нетен индекс N по цялата\nправдоподобна област на λ", "have")
    arrow(354, 183, 392, 262); arrow(915, 183, 645, 266); arrow(915, 183, 1188, 266); arrow(1480, 183, 1442, 262)
    arrow(491, 405, 491, 484); arrow(1334, 405, 1334, 484); arrow(887, 556, 946, 556)
    # надписът започва вдясно от кафявата прекъсната стрелка (x = 74), за да не се застъпва с върха ѝ
    ax.text(96, 664, "налично в AttentionLab", ha="left", va="center", fontsize=13, color=GREY, style="italic")
    box(396, 728, 1043, 115, "оценяване на единична, все още\nнепубликувана единица", "proto")
    arrow(495, 626, 598, 722); arrow(1331, 626, 1236, 722)
    box(100, 949, 783, 115, "изход: π и недостиг,\nс обявените допускания", "proto")
    box(952, 949, 783, 115, "интерфейс за редакцията:\nлента, а не точка", "proto")
    arrow(738, 846, 498, 946); arrow(1096, 846, 1326, 946)
    ax.text(100, 1110, "засенчено  –  реализирано в прототипа (AttentionLab2)", ha="left", va="center", fontsize=13, color=BROWN, style="italic")
    ax.text(1735, 1110, "прекъснат контур  –  предстои да бъде изградено", ha="right", va="center", fontsize=13, color=BROWN, style="italic")
    box(100, 1150, 783, 97, "калибриране по оператор", "todo")
    box(952, 1150, 783, 97, "оценена депрециация:\nзадържане и доверие", "todo")
    arrow(74, 1145, 74, 630, color=BROWN, ls=(0, (4, 3)))
    arrow(1762, 1145, 1762, 630, color=RED, ls=(0, (4, 3)))
    fig.savefig(path, dpi=150); plt.close(fig)

# ---------------- Фигура 5.5 ----------------
def fig55(path, p):
    r = regions(p); env, core = r["обвивка"], r["π = 1"]
    base = (0.23629019701460408, -0.12225288002430879)
    pi_base = float(share_pi(p, [base[0]], [base[1]])[0])
    ex = [("без маркери, съгласувана", -0.2133, -0.10),
          ("в устойчивата област, много съгласувана", 0.15, -1.00),
          ("над устойчивата област", 0.30, -0.10),
          ("интензивна и силно разминаваща се", 1.20, 1.10)]
    W, H = 1848, 1100
    fig = plt.figure(figsize=(W / 150, H / 150), dpi=150)
    ax = fig.add_axes([0.093, 0.115, 0.89, 0.84])
    ax.set_xlim(-0.26, 1.30); ax.set_ylim(0, 10)
    # деленията на оста са на същите места като линиите на мрежата, иначе линиите се четат като 0.2, 0.4…
    grid = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
    for x in grid:
        ax.axvline(x, color="#DADADA", lw=1.2, zorder=0)
    ax.set_xticks(grid)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GREY); ax.set_yticks([])
    ax.tick_params(axis="x", colors=GREY, labelsize=12)
    ax.set_xlabel("емоционален интензитет E (стандартизирани съставки)", color=GREY, fontsize=13)
    ax.text(-0.24, 9.75, "какво изобщо може да бъде препоръчано", fontsize=13, color=GREY, style="italic", va="center")
    ax.add_patch(Rectangle((env["E от"], 8.25), env["E до"] - env["E от"], 1.25, fc="#F0EEEA", ec=BROWN, lw=1.8))
    ax.text((env["E от"] + env["E до"]) / 2, 8.87, f"обединение на 5%-зоните:  E ∈ [{env['E от']:.2f}; {env['E до']:.2f}]",
            ha="center", va="center", fontsize=13, color=BROWN)
    ax.text(-0.24, 7.75, "какво остава вярно при всяко допускане", fontsize=13, color=GREY, style="italic", va="center")
    ax.add_patch(Rectangle((core["E от"], 5.85), core["E до"] - core["E от"], 1.25, fc=BROWN, ec=BROWN))
    ax.annotate(f"сечение при допустима загуба 30%:\nE ∈ [{core['E от']:.2f}; {core['E до']:.2f}],  Δ ≤ {core['Δ до']:.2f},  π = 1".replace("-", "−"),
                xy=(core["E до"] + 0.005, 6.55), xytext=(0.33, 6.6), fontsize=13, color=DARK, va="center",
                arrowprops=dict(arrowstyle="-", color=DARK, lw=1.2))
    ax.scatter([base[0]], [6.35], s=170, color=RED, zorder=3)
    ax.text(base[0], 5.35, f"базовият оптимум:\nπ = {pi_base:.2f}", ha="center", va="center", fontsize=13, color=RED)
    ax.text(-0.24, 4.35, "четири примерни публикации", fontsize=13, color=GREY, style="italic", va="center")
    ys = [3.35, 2.55, 1.75, 0.95]
    for (label, e, d), y in zip(ex, ys):
        pi = float(share_pi(p, [e], [d])[0])
        col = DARK if pi == 1 else (BROWN if pi > 0 else RED)
        ax.scatter([e], [y], s=170, color=col, zorder=3)
        txt = f"{label}   (Δ = {d:+.2f})   π = {pi:.2f}".replace("-", "−")
        if e < 0.7:
            ax.text(e + 0.03, y, txt, ha="left", va="center", fontsize=13, color=col)
        else:
            ax.text(e - 0.03, y, txt, ha="right", va="center", fontsize=13, color=col)
    fig.savefig(path, dpi=150); plt.close(fig)
    return pi_base, [(l, e, d, float(share_pi(p, [e], [d])[0])) for l, e, d in ex]



def main() -> int:
    out = DSS / "изходи"
    out.mkdir(parents=True, exist_ok=True)
    p = Params.load(PARAMS_FILE)
    fig54(out / "В2_DSS_Фигура_5_4.png")
    pi_base, examples = fig55(out / "В2_DSS_Фигура_5_5.png", p)
    print(f"π в базовия оптимум: {pi_base:.2f}")
    for label, e, d, pi in examples:
        print(f"{label}: E = {e:+.2f}, Δ = {d:+.2f}, π = {pi:.2f}")
    print(f"записано в {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
