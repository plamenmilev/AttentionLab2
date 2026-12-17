"""Интерфейс за редакцията (прототип за видео платформата).

    streamlit run dss/app.py

Показва за всяка формулировка позицията спрямо препоръчаната област, дела π
и кои признаци местят позицията. Не показва прогноза за гледания, оценка
„добро“ или „лошо“ и не пренаписва заглавието (Таблица 5.6).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from dss.model import (ALPHA_STRICT, ALPHA_WORK, LABELS, PARAMS_FILE, Embedder, Lexicon, Params,  # noqa: E402
                       config_vectors, evaluate, inside, rank_key, regions, v1_root)

NAMES = {"t_arousal": "лексика на възбуда", "t_abs_valence": "сила на оценката (положителна или отрицателна)",
         "t_intensifier": "усилватели", "t_exclamations": "удивителни знаци",
         "t_superlative": "превъзходна степен", "t_imperative": "повелително наклонение"}


@st.cache_resource
def resources():
    p = Params.load(PARAMS_FILE)
    vec = config_vectors()
    return p, Lexicon(v1_root()), Embedder(vec["clip_text_model"], vec["clip_image_model"]), regions(p)


def band_plot(p: Params, region: dict, points: list[tuple[str, float, float]]):
    ge, gd = np.meshgrid(np.linspace(*p.grid_e, 120), np.linspace(*p.grid_d, 120))
    union = inside(p, ge.ravel(), gd.ravel(), ALPHA_STRICT).any(axis=0).reshape(ge.shape)
    core = inside(p, ge.ravel(), gd.ravel(), ALPHA_WORK).all(axis=0).reshape(ge.shape)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.contourf(ge, gd, union.astype(float), levels=[0.5, 1.5], colors=["#c9d7ea"])
    ax.contourf(ge, gd, core.astype(float), levels=[0.5, 1.5], colors=["#2f5d8a"])
    for label, e, d in points:
        ax.scatter([e], [d], color="#b03a2e", zorder=3)
        ax.annotate(label, (e, d), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("емоционален интензитет E (SD)")
    ax.set_ylabel("разминаване Δ (SD)")
    ax.set_xlim(p.grid_e[0], min(p.grid_e[1], 1.2))
    ax.set_ylim(-1.0, 1.0)
    ax.set_title("Светло: обединение на петпроцентните зони; тъмно: π = 1 при α = 0.30", fontsize=9)
    return fig


def main() -> None:
    st.set_page_config(page_title="Подпомагане на решения – прототип", layout="wide")
    st.title("Подпомагане на решения за заглавие и миниатюра")
    st.caption("Прототип за видео платформата. " + LABELS["смисъл"])
    try:
        p, lex, emb, region = resources()
    except Exception as exc:  # pragma: no cover
        st.error(f"Параметрите не са заредени: {exc}. Пусни първо `python -B -m dss.build_params`.")
        return
    with st.sidebar:
        st.subheader("Задължителни обозначения")
        for v in LABELS.values():
            st.write(v)
        st.write(f"Изградено върху {p.scope.get('двойки в модела на C2', '?')} двойки от "
                 f"{p.scope.get('оператори', '?')} оператора.")
        st.write("Не се показват: прогноза за гледания; оценка „добро“ или „лошо“; автоматично пренаписване.")

    image = st.file_uploader("Миниатюра", type=["jpg", "jpeg", "png", "webp"])
    titles = [st.text_input(f"Формулировка {k}", key=f"t{k}") for k in (1, 2, 3)]
    lead = st.text_area("По желание: началото на текста (до 600 знака)", max_chars=600)
    titles = [t.strip() for t in titles if t.strip()]
    if not (image and titles and st.button("Подреди формулировките")):
        return

    picture = Image.open(image).convert("RGB")
    raws = emb.dissonance(titles, [picture] * len(titles))
    results = [evaluate(p, lex, t, float(r), lead, region) for t, r in zip(titles, raws)]
    order = sorted(range(len(results)), key=lambda i: rank_key(results[i]))

    st.subheader("Подредба")
    st.dataframe(pd.DataFrame([{
        "място": k + 1, "формулировка": results[i].title, "π (α = 0.30)": round(results[i].pi, 2),
        "π (α = 0.05)": round(results[i].pi_strict, 2), "E (SD)": round(results[i].E, 3),
        "Δ (SD)": round(results[i].Δ, 3), "степен": results[i].level,
        "разстояние до π = 1 (SD)": round(results[i].gap["разстояние (SD)"], 2) if results[i].gap else None} for k, i in enumerate(order)]),
        hide_index=True, use_container_width=True)
    left, right = st.columns([3, 2])
    with left:
        st.pyplot(band_plot(p, region, [(str(k + 1), results[i].E, results[i].Δ) for k, i in enumerate(order)]))
    with right:
        st.image(picture, caption="Миниатюра", use_container_width=True)

    for k, i in enumerate(order):
        r = results[i]
        with st.expander(f"{k + 1}. {r.title}", expanded=(k == 0)):
            st.write(r.message)
            st.dataframe(pd.DataFrame([{"признак": NAMES.get(c, c), "стойност": round(r.features[c], 4),
                                        "принос към E (SD)": round(r.e_parts.get(c, 0.0), 3)}
                                       for c in p.intensity]), hide_index=True, use_container_width=True)
            st.caption("Дял на допусканията, при които формулировката е в областта, по цена на интензитета λ_E: "
                       + ", ".join(f"{le:.2f}: {v:.0%}" for le, v in r.by_lambda_e.items()))


main()
