import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .data_cv import read_tsv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-dir", required=True)
    ap.add_argument("--out", default="results/cv_stats.json")
    args = ap.parse_args()
    cv = Path(args.cv_dir)

    stats, speakers, sentences = {}, {}, {}
    for split in ["train", "dev", "test"]:
        f = cv / f"{split}.tsv"
        if not f.exists():
            print(f"[!] {f} tidak ditemukan, dilewati")
            continue
        rows = read_tsv(f)
        lens = np.array([len(r["sentence"].split()) for r in rows]) if rows else np.array([0])
        speakers[split] = {r["client_id"] for r in rows}
        sentences[split] = {r["sentence"].strip().lower() for r in rows}
        s = {
            "clips": len(rows),
            "speakers": len(speakers[split]),
            "words_per_sentence_mean": round(float(lens.mean()), 2),
            "words_per_sentence_p50": float(np.median(lens)),
            "words_per_sentence_p95": float(np.quantile(lens, 0.95)),
        }
        for col in ("gender", "age", "accents"):
            if rows and col in rows[0]:
                s[col] = dict(Counter(r[col] or "(kosong)" for r in rows).most_common(8))
        stats[split] = s

    # durasi (jika clip_durations.tsv tersedia)
    dur_file = cv / "clip_durations.tsv"
    if dur_file.exists():
        d = read_tsv(dur_file)
        if d:
            key = [k for k in d[0].keys() if k.startswith("duration")][0]
            stats["total_hours_all_clips"] = round(sum(float(r[key]) for r in d) / 1000 / 3600, 2)

    # kebocoran antar split
    leak = {}
    names = list(speakers)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            leak[f"speaker_overlap_{a}_{b}"] = len(speakers[a] & speakers[b])
            leak[f"sentence_overlap_{a}_{b}"] = len(sentences[a] & sentences[b])
    stats["leakage_check"] = leak

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if any(v > 0 for k, v in leak.items() if k.startswith("speaker")):
        print("\n[PERINGATAN] Ada pembicara yang sama di dua split -> evaluasi bisa terlalu optimis!")
    else:
        print("\nOK: tidak ada pembicara yang sama antar split.")


if __name__ == "__main__":
    main()
