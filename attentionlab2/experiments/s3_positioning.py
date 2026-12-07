"""S3 – Позициониране на медиите: клъстерен анализ K-Means.

Извадка и дефиниции: `s03_positioning.py` на вариант 1.
  * платформа: уеб; единица: медията; медии с поне 300 публикации;
  * конструктните индекси са стандартизирани върху анализирания разрез (уеб);
  * профилът на медията е средната на всеки индекс; липсваща стойност се замества със средната по медии;
  * броят на клъстерите се избира по силует между 2 и 6;
  * индексът на таблоидност е средната на подмамване, негативност, възбуда и забележимост.
Метод: K-Means (20 начални разбивки, случайно начало от конфигурацията) – същият
метод като във вариант 1. Проекцията по главни компоненти остава само за
изобразяването (решение на автора, т. 11.3 на заданието).

Добавка от 24.11.2026 (раздел 18 на „методи и решения“): теглата на конструктите в
двете главни компоненти, по които е начертана фигурата, и делът на вариацията на
всяка от тях. Това са числата на същата проекция; нов анализ няма.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import Experiment, Result, register
from ..features import CONSTRUCT_INDICES, feature_columns

MIN_ITEMS = 300
TABLOID = ["подмамване", "негативност", "емоционална възбуда", "забележимост"]


def outlet_profiles(data, platform: str) -> tuple[pd.DataFrame, pd.Series]:
    """Средният конструктен индекс на всяка медия; стандартизацията е върху разреза."""
    usable, _ = feature_columns(data.path("frame"))
    unit = data.read("frame", ["outlet_name"], platforms=[platform])["outlet_name"].astype(str)
    profile = {}
    for construct, columns in CONSTRUCT_INDICES.items():
        present = [c for c in columns if c in usable]
        if not present:
            continue
        block = data.read("frame", present, platforms=[platform]).astype(float)
        z = (block - block.mean()) / block.std().replace(0, np.nan)
        score = z.mean(axis=1)
        profile[construct] = score.groupby(unit.to_numpy()).mean()
    return pd.DataFrame(profile), unit.value_counts()


@register
class Positioning(Experiment):
    id = "S3"
    title = "Позициониране на медиите"
    question = "Групират ли се медиите в различими профили по стратегиите си за привличане на внимание?"
    method = "Клъстерен анализ K-Means; брой клъстери по силует; главни компоненти само за изобразяването"
    v1_method = "K-Means; главни компоненти за изобразяването"
    v1_module = "attentionlab/experiments/s03_positioning.py"
    defaults = {"platform": "web"}

    def run(self, data, platform: str = "web", **params) -> Result:
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score

        res = Result()
        seed = data.cfg.seed
        profile, sizes = outlet_profiles(data, platform)
        min_items = MIN_ITEMS if not data.sample else max(20, int(MIN_ITEMS * data.sample / 3_480_025))
        profile = profile.loc[[u for u in profile.index if sizes.get(u, 0) >= min_items]]
        profile = profile.dropna(axis=1, how="all")
        constructs = list(profile.columns)
        matrix = profile.fillna(profile.mean()).to_numpy()

        sil = []
        for k in range(2, min(7, len(profile))):
            labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(matrix)
            sil.append((k, float(silhouette_score(matrix, labels))))
        chosen = max(sil, key=lambda p: p[1])[0] if sil else 2
        km = KMeans(n_clusters=chosen, n_init=20, random_state=seed).fit(matrix)
        labels = km.labels_
        separation = float(silhouette_score(matrix, labels))

        out = profile.copy()
        out["клъстер"] = labels + 1
        parts = [c for c in TABLOID if c in constructs]
        if parts:
            out["индекс на таблоидност"] = profile[parts].mean(axis=1)
        pca = PCA(n_components=2, random_state=seed)
        coords = pca.fit_transform(matrix)
        out["PC1 (за фигурата)"], out["PC2 (за фигурата)"] = coords[:, 0], coords[:, 1]

        centers = pd.DataFrame(km.cluster_centers_, columns=constructs)
        centers.insert(0, "Cluster", range(1, chosen + 1))
        counts = pd.Series(labels + 1).value_counts().sort_index()
        res.table("Final Cluster Centers", centers)
        res.table("Number of Cases in each Cluster", pd.DataFrame({"Cluster": counts.index, "N": counts.to_numpy()}))
        res.table("Профил на единиците", out.reset_index(names="единица"))
        res.table("Избор на брой клъстери", pd.DataFrame(sil, columns=["клъстери", "силует"]))
        # добавка от 24.11.2026 (раздел 18): теглата в двете компоненти на фигурата
        loadings = pd.DataFrame({"конструкт": constructs, "PC1": pca.components_[0], "PC2": pca.components_[1]})
        loadings = loadings.reindex(loadings["PC1"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        res.table("Тегла на конструктите в главните компоненти (за фигурата)", loadings)
        res.metric("обяснена вариация PC1", float(pca.explained_variance_ratio_[0]))
        res.metric("обяснена вариация PC2", float(pca.explained_variance_ratio_[1]))
        if "индекс на таблоидност" in out:
            res.table("Класация по таблоидност", out[["индекс на таблоидност", "клъстер"]]
                      .sort_values("индекс на таблоидност", ascending=False).reset_index(names="единица"))
        res.metric("единици", float(len(profile)))
        res.metric("клъстери", float(chosen))
        res.metric("силует", separation)
        res.metric("обяснена вариация PC1+PC2", float(pca.explained_variance_ratio_[:2].sum()))
        singles = [str(profile.index[labels == lab][0]) for lab, n in pd.Series(labels).value_counts().items() if n == 1]
        res.metric("клъстери с една единица", float(len(singles)))
        if singles:
            res.metric("единици в собствен клъстер", ", ".join(singles))
            res.note(f"Силует {separation:.2f}, но {len(singles)} клъстер(а) съдържа(т) по една единица "
                     f"({', '.join(singles)}). Високият силует идва от отделянето на една медия, а не от намирането "
                     "на групи; не се цитира като доказателство за разделение по тип.")
        res.dataset = profile.reset_index(names="единица")
        res.note(f"Платформа: {platform}. Индексите са стандартизирани върху разреза, както във вариант 1.")
        res.note("Индексът на таблоидност описва форма, не съдържание или качество.")
        if data.sample:
            res.note(f"ПРОБА: прагът за медия е {min_items} публикации вместо {MIN_ITEMS}.")
        return res
