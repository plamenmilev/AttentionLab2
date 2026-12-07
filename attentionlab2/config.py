"""Зареждане на конфигурацията и на пътищата.

Пътищата в config.yaml са записани по начина на Windows (с обратна наклонена
черта). Тук се превръщат в пътища на текущата система, за да работи същият код
и на работната станция на автора, и във виртуалната машина за проби.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _rel(p: str) -> Path:
    """Относителен път от конфигурацията -> път на текущата система."""
    return Path(*PureWindowsPath(p).parts)


@dataclass
class Config:
    raw: dict
    root: Path
    v1_root: Path

    # --- общи ---
    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 42))

    @property
    def alpha(self) -> float:
        return float(self.raw.get("alpha", 0.05))

    @property
    def variant(self) -> str:
        return self.raw.get("variant_label", "Вариант 2")

    # --- папки ---
    @property
    def snapshot_dir(self) -> Path:
        return self.root / _rel(self.raw["snapshot"]["dir"])

    @property
    def reference_dir(self) -> Path:
        """Копие на еталона (метрики.csv и др.) в AttentionLab2."""
        return self.root / _rel(self.raw["snapshot"]["reference_copy_dir"])

    @property
    def v1_reference_dir(self) -> Path:
        return self.v1_root / _rel(self.raw["v1"]["reference_dir"])

    def output_dir(self, sample: bool) -> Path:
        key = "sample" if sample else "full"
        return self.root / _rel(self.raw["outputs"][key])

    # --- файлове на снимката ---
    def snapshot_entries(self) -> list[dict]:
        out = []
        for e in self.raw["snapshot"]["files"]:
            rel = _rel(e["path"])
            out.append(
                {
                    "key": e["key"],
                    "rel": rel,
                    "copy": bool(e.get("copy", True)),
                    "source": self.v1_root / rel,
                    # произходът се записва с пътя на работната станция, не с този на текущата система
                    "origin": str(PureWindowsPath(self.raw["v1"]["root"]) / e["path"]),
                    "target": self.snapshot_dir / rel.name,
                }
            )
        return out

    def input_path(self, key: str) -> Path:
        """Път до входен файл по краткото му име.

        Копираните файлове се четат от снимката; некопираните (кешът с
        векторите) – от мястото им във вариант 1, само за четене.
        """
        for e in self.snapshot_entries():
            if e["key"] == key:
                return e["target"] if e["copy"] else e["source"]
        raise KeyError(f"Няма входен файл с име „{key}“ в config.yaml")


def load_config(path: str | os.PathLike | None = None, v1_root: str | None = None) -> Config:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    v1 = v1_root or os.environ.get("ATTENTIONLAB_V1") or raw["v1"]["root"]
    return Config(raw=raw, root=cfg_path.resolve().parent, v1_root=Path(v1))
