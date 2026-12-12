"""Pemuat data Common Voice (TSV) dan manifest buatan sendiri."""
import csv
import random
from pathlib import Path


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def load_cv_split(cv_dir, split: str):
    """cv_dir = folder bahasa, mis. cv-corpus-24.0-.../id (berisi train.tsv, clips/, ...)."""
    cv_dir = Path(cv_dir)
    rows = read_tsv(cv_dir / f"{split}.tsv")
    return [
        {"path": cv_dir / "clips" / r["path"], "sentence": r["sentence"], "client_id": r.get("client_id", "")}
        for r in rows
    ]


def load_manifest(manifest, audio_root=None):
    """TSV dengan kolom 'path' dan 'sentence' (untuk rekaman presentasi sendiri)."""
    root = Path(audio_root) if audio_root else Path(manifest).parent
    rows = read_tsv(manifest)
    return [{"path": root / r["path"], "sentence": r["sentence"], "client_id": ""} for r in rows]


def subsample(items, limit, seed: int = 0):
    if not limit or limit >= len(items):
        return items
    return random.Random(seed).sample(items, limit)
