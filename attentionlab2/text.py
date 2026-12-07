"""Подготовка на българския текст и TF-IDF.

Веригата е същата като във вариант 1 (`attentionlab/nlp.py`, функция `preprocess`):
почистване → токени → стоп-думи → лематизация със simplemma (без собствените
имена) → втори филтър по лемата. Написана е тук наново; списъците със
стоп-думи са пренесени от вариант 1 като файлове в `resources/`.

TF-IDF е обикновен (без свеждане на размерността): scikit-learn TfidfVectorizer
върху лемите, с параметрите от config.yaml. Близостта между два текста е
косинусът между техните TF-IDF вектори.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

_RES = Path(__file__).resolve().parent / "resources"


def _load(name: str) -> frozenset[str]:
    lines = (_RES / name).read_text(encoding="utf-8").splitlines()
    return frozenset(w.strip() for w in lines if w.strip() and not w.startswith("#"))


STOP_WORDS = _load("stop_words_bg.txt")
STOP_LEMMAS = _load("stop_lemmas_bg.txt")

_HTML_ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")
_URL = re.compile(r"https?://\S+|www\.\S+")
_TOKEN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)


def clean(text) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _URL.sub(" ", text)
    text = _HTML_ENTITY.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _proper_noun(token: str, position: int) -> bool:
    """Главна буква извън началото или изцяло главни букви – лематизацията го подминава."""
    if not token or not token[0].isupper():
        return False
    if token.isupper() and len(token) >= 2:
        return True
    return position > 0


@lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    import simplemma
    return simplemma.lemmatize(word, lang="bg")


def preprocess(text, min_length: int = 2) -> list[str]:
    out = []
    for position, surface in enumerate(_TOKEN.findall(clean(text))):
        low = surface.lower()
        if low in STOP_WORDS:
            continue
        token = surface if _proper_noun(surface, position) else lemma(low)
        if len(token) < min_length:
            continue
        if token.lower() in STOP_WORDS or token.lower() in STOP_LEMMAS:
            continue
        out.append(token)
    return out


def lemmatized(texts) -> list[str]:
    """Всеки текст като низ от леми, разделени с интервал."""
    return [" ".join(preprocess(t)) for t in texts]


def tfidf_pair_similarity(left: list[str], right: list[str], params: dict):
    """Косинусова близост по TF-IDF за подравнени двойки текстове.

    Речникът и IDF се оценяват върху всички различни текстове от двете страни.
    Връща близостта за всяка двойка и описание на векторизатора.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    a, b = lemmatized(left), lemmatized(right)
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=True,
                          ngram_range=tuple(params.get("ngram_range", (1, 1))),
                          min_df=int(params.get("min_df", 1)),
                          sublinear_tf=bool(params.get("sublinear_tf", False)),
                          norm=params.get("norm", "l2"))
    vec.fit(sorted(set(a) | set(b)))
    A, B = vec.transform(a), vec.transform(b)
    sim = np.asarray(A.multiply(B).sum(axis=1)).ravel()     # векторите са с норма 1
    empty = (np.asarray(A.sum(axis=1)).ravel() == 0) | (np.asarray(B.sum(axis=1)).ravel() == 0)
    sim = np.where(empty, np.nan, sim)
    info = {"термини": len(vec.vocabulary_), "документи": len(set(a) | set(b)), "празни след подготовката": int(empty.sum())}
    return sim, a, b, info
