"""Моментна снимка на входа.

Копира готовите таблици на вариант 1 в data\\вход и записва манифест:
файл, размер, SHA-256, дата на промяна, път на произход, запис на вариант 1.
От папката на вариант 1 само се чете.

Команди:
    python -m attentionlab2.snapshot make      # копира и записва манифеста
    python -m attentionlab2.snapshot verify    # сверява снимката с манифеста
    python -m attentionlab2.snapshot ensure    # прави я, ако я няма, и я сверява
    python -m attentionlab2.snapshot make --only frame matched   # само част от файловете
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

from .config import Config, load_config

MANIFEST = "МАНИФЕСТ.csv"
FIELDS = [
    "ключ", "файл", "размер_байта", "sha256", "променен_utc", "произход",
    "копиран", "sha256_на_копието", "съвпада", "запис_вариант1", "снимано_utc",
]


def sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:          # само четене
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def v1_commit(root: Path) -> str:
    """Записът, на който стои хранилището на вариант 1 (чете .git, без да пуска git)."""
    try:
        head = (root / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head[:7]
        ref = head.split(" ", 1)[1].strip()
        ref_file = root / ".git" / ref
        if ref_file.exists():
            return ref_file.read_text(encoding="utf-8").strip()[:7]
        packed = root / ".git" / "packed-refs"
        if packed.exists():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split(" ", 1)[0][:7]
    except OSError:
        pass
    return "неизвестен"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_manifest(cfg: Config) -> dict[str, dict]:
    path = cfg.snapshot_dir / MANIFEST
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["ключ"]: r for r in csv.DictReader(f)}


def write_manifest(cfg: Config, rows: dict[str, dict]) -> Path:
    cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.snapshot_dir / MANIFEST
    order = [e["key"] for e in cfg.snapshot_entries()]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in order:
            if k in rows:
                w.writerow(rows[k])
    return path


def make(cfg: Config, only: list[str] | None = None, log=print) -> Path:
    rows = read_manifest(cfg)
    commit = v1_commit(cfg.v1_root)
    expected = cfg.raw["v1"]["commit"]
    if commit != "неизвестен" and not commit.startswith(expected) and not expected.startswith(commit):
        log(f"ВНИМАНИЕ: вариант 1 е на запис {commit}, а в конфигурацията е {expected}.")
    cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)

    for e in cfg.snapshot_entries():
        if only and e["key"] not in only:
            continue
        src: Path = e["source"]
        if not src.exists():
            log(f"ЛИПСВА във вариант 1: {src}")
            continue
        st = src.stat()
        t0 = time.time()
        src_hash = sha256(src)
        row = {
            "ключ": e["key"],
            "файл": src.name,
            "размер_байта": st.st_size,
            "sha256": src_hash,
            "променен_utc": _iso(st.st_mtime),
            "произход": e["origin"],
            "копиран": "да" if e["copy"] else "не (чете се от вариант 1)",
            "sha256_на_копието": "",
            "съвпада": "",
            "запис_вариант1": commit,
            "снимано_utc": _iso(time.time()),
        }
        if e["copy"]:
            dst: Path = e["target"]
            if not (dst.exists() and dst.stat().st_size == st.st_size and sha256(dst) == src_hash):
                shutil.copyfile(src, dst)
                shutil.copystat(src, dst)
            row["sha256_на_копието"] = sha256(dst)
            row["съвпада"] = "да" if row["sha256_на_копието"] == src_hash else "НЕ"
        rows[e["key"]] = row
        log(f"{e['key']:<13} {st.st_size/1e6:>9.1f} MB  {src_hash[:12]}  "
            f"{row['съвпада'] or '-':<3} {time.time()-t0:5.1f} s")

    # Еталонът за сравнение (малки файлове) – копие в data\еталон
    ref_src = cfg.v1_reference_dir
    if ref_src.exists() and not only:
        cfg.reference_dir.mkdir(parents=True, exist_ok=True)
        ref_rows = []
        for name in cfg.raw["snapshot"].get("reference_files", []):
            s = ref_src / name
            if not s.exists():
                log(f"ЛИПСВА в еталона: {s}")
                continue
            d = cfg.reference_dir / name
            shutil.copyfile(s, d)
            ref_rows.append({"файл": name, "размер_байта": s.stat().st_size,
                             "sha256": sha256(d), "променен_utc": _iso(s.stat().st_mtime),
                             "произход": str(PureWindowsPath(cfg.raw["v1"]["root"]) / cfg.raw["v1"]["reference_dir"] / name)})
        # таблиците на замразената батерия (.csv) – за сравнение ред по ред
        tables_src = ref_src / "таблици"
        if tables_src.exists():
            for s in sorted(tables_src.rglob("*.csv")):
                d = cfg.reference_dir / "таблици" / s.relative_to(tables_src)
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(s, d)
                ref_rows.append({"файл": str(PureWindowsPath("таблици") / PureWindowsPath(*s.relative_to(tables_src).parts)),
                                 "размер_байта": s.stat().st_size, "sha256": sha256(d),
                                 "променен_utc": _iso(s.stat().st_mtime),
                                 "произход": str(PureWindowsPath(cfg.raw["v1"]["root"]) / cfg.raw["v1"]["reference_dir"]
                                                 / "таблици" / PureWindowsPath(*s.relative_to(tables_src).parts))})
        with open(cfg.reference_dir / MANIFEST, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["файл", "размер_байта", "sha256", "променен_utc", "произход"])
            w.writeheader()
            w.writerows(ref_rows)

    path = write_manifest(cfg, rows)
    log(f"Манифест: {path}")
    return path


def verify(cfg: Config, log=print) -> bool:
    rows = read_manifest(cfg)
    if not rows:
        log("Няма манифест – първо: python -m attentionlab2.snapshot make")
        return False
    ok = True
    for e in cfg.snapshot_entries():
        r = rows.get(e["key"])
        if r is None:
            log(f"{e['key']:<13} няма го в манифеста")
            ok = False
            continue
        path = e["target"] if e["copy"] else e["source"]
        if not path.exists():
            log(f"{e['key']:<13} ЛИПСВА: {path}")
            ok = False
            continue
        same = sha256(path) == r["sha256"]
        ok &= same
        log(f"{e['key']:<13} {'съвпада' if same else 'РАЗЛИЧЕН ОТ МАНИФЕСТА'}")
    return ok


def input_hashes(cfg: Config, keys: list[str]) -> dict[str, str]:
    """Контролните суми на използваните входни файлове – за провенанса."""
    rows = read_manifest(cfg)
    return {k: (rows[k]["sha256"][:16] if k in rows else "няма манифест") for k in keys}


def main(argv=None) -> int:
    from . import safe_console
    safe_console()
    ap = argparse.ArgumentParser(description="Моментна снимка на входа на вариант 2")
    ap.add_argument("command", choices=["make", "verify", "ensure"])
    ap.add_argument("--only", nargs="*", help="само тези ключове от config.yaml")
    ap.add_argument("--v1", help="път до папката на вариант 1 (само за четене)")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.v1)
    if a.command == "make":
        make(cfg, a.only)
        return 0
    if a.command == "ensure":          # прави снимката, ако я няма, и я сверява
        if not (cfg.snapshot_dir / MANIFEST).exists():
            make(cfg)
    return 0 if verify(cfg) else 1


if __name__ == "__main__":
    sys.exit(main())
