#!/usr/bin/env python3
"""Sync ai_models storage between the Colab VM (/content/storage) and Google Drive. Stdlib only.

  python ai_models/scripts/colab_sync.py save    replay news runs/bybit_3day models
  python ai_models/scripts/colab_sync.py restore replay news runs/bybit_3day models
  python ai_models/scripts/colab_sync.py save --list replay

Items are paths relative to the storage root (replay, news, runs/<run_name>, ...). The special item `models` maps to --models-dir
(default <repo>/artifacts/models) and is stored under <drive>/models. Copy is rsync-like: files whose size and mtime match are skipped;
every copy goes to a temp file first and is renamed into place (a disconnect never leaves a half-written file). Nothing is deleted. --exclude NAME skips any path component with that name.
Defaults: --storage $AI_MODELS_STORAGE or /content/storage ; --drive $DRIVE_DIR or /content/drive/MyDrive/quoteo.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _same(a: Path, b: Path) -> bool:
    try:
        sa, sb = a.stat(), b.stat()
    except FileNotFoundError:
        return False
    return sa.st_size == sb.st_size and int(sa.st_mtime) == int(sb.st_mtime)


def copy_tree(src: Path, dst: Path, exclude: tuple[str, ...] = ()) -> tuple[int, int, int]:
    """Returns (copied, skipped, bytes_copied). src may be a file or a directory."""
    copied = skipped = nbytes = 0
    files = [(src, dst)] if src.is_file() else [(p, dst / p.relative_to(src)) for p in sorted(src.rglob("*")) if p.is_file()]
    for s, d in files:
        if exclude and set(exclude) & set(s.relative_to(src).parts if src.is_dir() else ()):
            continue
        if s.name.endswith(".tmp") or s.name.startswith(".colab_sync_"):
            continue
        if _same(s, d):
            skipped += 1
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_name(f".colab_sync_{d.name}.part")
        shutil.copyfile(s, tmp)
        shutil.copystat(s, tmp)
        os.replace(tmp, d)
        copied += 1
        nbytes += s.stat().st_size
    return copied, skipped, nbytes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["save", "restore"])
    ap.add_argument("items", nargs="*", help="paths relative to storage, or `models`")
    ap.add_argument("--storage", default=os.environ.get("AI_MODELS_STORAGE", "/content/storage"))
    ap.add_argument("--drive", default=os.environ.get("DRIVE_DIR", "/content/drive/MyDrive/quoteo"))
    ap.add_argument("--models-dir", default=str(REPO / "artifacts" / "models"))
    ap.add_argument("--exclude", action="append", default=[], help="skip any file/dir with this name inside an item (e.g. --exclude features)")
    ap.add_argument("--list", action="store_true", help="show what each item would sync and exit")
    a = ap.parse_args()
    storage, drive = Path(a.storage), Path(a.drive)
    if a.mode == "save" and not drive.parent.exists():
        print(f"drive location {drive.parent} does not exist: mount Google Drive first", file=sys.stderr)
        return 2
    for it in a.items:
        rel = it.strip("/")
        if ".." in Path(rel).parts:
            print(f"refusing item with '..': {it}", file=sys.stderr)
            return 2
        local = Path(a.models_dir) if rel == "models" else storage / rel
        remote = drive / ("models" if rel == "models" else f"storage/{rel}")
        src, dst = (local, remote) if a.mode == "save" else (remote, local)
        if not src.exists():
            print(f"[{a.mode}] {it}: nothing at {src} (skipped)")
            continue
        if a.list:
            n = 1 if src.is_file() else sum(1 for p in src.rglob("*") if p.is_file())
            print(f"[{a.mode}] {it}: {n} files  {src} -> {dst}")
            continue
        c, s, b = copy_tree(src, dst, tuple(a.exclude))
        print(f"[{a.mode}] {it}: copied {c} files ({b / 1e6:.1f} MB), unchanged {s}  {src} -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
