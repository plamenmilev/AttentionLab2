"""Четене на готовите вектори от кеша на вариант 1 (`data\\cache\\embeddings.sqlite`).

Във вариант 2 не се пресмятат нови вектори: ембедингите са елемент, запазен по
решение на автора, и се взимат такива, каквито вариант 1 ги е записал. Кешът се
отваря само за четене (`mode=ro&immutable=1`), така че в папката на вариант 1 не
се създава и не се променя нито един файл.

Ключът е този на вариант 1 (`attentionlab/embeddings.py`, `_cache_key`):
sha256("<име на модела>\\x00<текст>"). За изображение „текстът“ е
"<абсолютен път с прави наклонени черти>|<размер на файла в байтове>", като
пътят е този на работната станция, на която вариант 1 е кодирал миниатюрите.
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path, PureWindowsPath

import numpy as np

from .config import Config

CHUNK = 500


def cache_key(text: str, model: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode("utf-8")).hexdigest()


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


class VectorCache:
    """Достъп само за четене до кеша с вектори на вариант 1."""

    def __init__(self, source):
        """source е `Data` (тогава кешът се записва сред използваните входове) или `Config`."""
        cfg: Config = getattr(source, "cfg", source)
        self.cfg = cfg
        self.settings = cfg.raw["vectors"]
        self.path = Path(source.path("embeddings") if hasattr(source, "used") else cfg.input_path("embeddings"))
        if not self.path.exists():
            raise FileNotFoundError(f"Липсва кешът с вектори: {self.path}")
        # absolute(), не resolve(): при мрежово устройство resolve() връща UNC път, който SQLite не приема в URI
        self._con = sqlite3.connect(self.path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)

    # ---- общо ----
    def get(self, keys: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        unique = list(dict.fromkeys(keys))
        for start in range(0, len(unique), CHUNK):
            chunk = unique[start:start + CHUNK]
            marks = ",".join("?" * len(chunk))
            for key, dim, blob in self._con.execute(
                    f"SELECT key, dim, vector FROM embeddings WHERE key IN ({marks})", chunk):
                found[key] = np.frombuffer(blob, dtype=np.float32).reshape(dim)
        return found

    def _matrix(self, keys: list[str | None], dim: int) -> tuple[np.ndarray, int]:
        """Матрица в реда на ключовете; ред без вектор е NaN. Връща и броя на липсващите."""
        found = self.get([k for k in keys if k is not None])
        out = np.full((len(keys), dim), np.nan, dtype=np.float32)
        missing = 0
        for i, k in enumerate(keys):
            v = found.get(k) if k is not None else None
            if v is None or v.shape[0] != dim:
                missing += 1
            else:
                out[i] = v
        return out, missing

    # ---- текст (многоезичният модел за изречения) ----
    def text(self, texts, normalize: bool = True) -> tuple[np.ndarray, int]:
        """Векторите на заглавията, както ги връща `TextEmbedder.encode` във вариант 1."""
        model = self.settings["text_model"]
        keys = [cache_key("" if t is None or t != t else str(t).strip(), model) for t in texts]
        m, missing = self._matrix(keys, int(self.settings["text_dim"]))
        return (normalize_rows(m) if normalize else m), missing

    # ---- общо пространство текст–образ (CLIP) ----
    def clip_text(self, texts) -> tuple[np.ndarray, int]:
        """Както `CrossModalEmbedder.encode_text`: без подрязване и без нормиране."""
        model = self.settings["clip_text_model"]
        keys = [cache_key(str(t), model) for t in texts]
        return self._matrix(keys, int(self.settings["clip_dim"]))

    def clip_images(self, relative_paths) -> tuple[np.ndarray, int]:
        """Както `CrossModalEmbedder.encode_images`: ред без файл или без вектор е NaN.

        Размерът на файла се чете от папката с миниатюри на вариант 1 (само
        `stat`, файлът не се отваря); пътят в ключа е този на работната станция.
        """
        model = self.settings["clip_image_model"]
        raw_dir = self.cfg.v1_root / Path(*PureWindowsPath(self.settings["raw_dir"]).parts)
        key_root = PureWindowsPath(self.cfg.raw["v1"]["root"]) / self.settings["raw_dir"]
        keys: list[str | None] = []
        for value in relative_paths:
            if not isinstance(value, str) or not value.strip():
                keys.append(None)
                continue
            parts = PureWindowsPath(value).parts
            local = raw_dir.joinpath(*parts)
            try:
                size = local.stat().st_size
            except OSError:
                keys.append(None)
                continue
            keys.append(cache_key(f"{(key_root.joinpath(*parts)).as_posix()}|{size}", model))
        return self._matrix(keys, int(self.settings["clip_dim"]))

    def close(self) -> None:
        self._con.close()
