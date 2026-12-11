"""Check whether the dataset's train / valid / test splits share near-duplicate frames.

Roboflow exports name files "<original-name>_<ext>.rf.<hash>.jpg". Frames cut from
the same clip usually share the original-name prefix, and consecutive frames look
almost identical. We check both:

  1. source-name overlap: same original filename in two splits (augmented copies)
  2. visual near-duplicates: 16x16 grayscale difference-hash; for every valid/test
     image, the smallest Hamming distance to any train image. Distance <= 10 (of
     256 bits) means "practically the same frame".

Usage:
    python3 scripts/check_split_leakage.py
Writes results/split_leakage.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "datasets" / "football-players-ball-ojdzs"
NEAR_DUP_BITS = 10
HASH_N = 16


def dhash(path: Path) -> np.ndarray:
    im = Image.open(path).convert("L").resize((HASH_N + 1, HASH_N), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def source_name(p: Path) -> str:
    return re.sub(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", "", p.stem, flags=re.I)


def main() -> None:
    splits = {}
    for s in ("train", "valid", "test"):
        d = DATA / s / "images"
        splits[s] = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    names = {s: {source_name(p) for p in ps} for s, ps in splits.items()}
    hashes = {s: np.stack([dhash(p) for p in ps]) for s, ps in splits.items()}

    report = {"counts": {s: len(ps) for s, ps in splits.items()},
              "near_dup_threshold_bits": NEAR_DUP_BITS, "hash_bits": HASH_N * HASH_N}
    for s in ("valid", "test"):
        dist = (hashes[s][:, None, :] != hashes["train"][None, :, :]).sum(axis=2)
        nearest = dist.min(axis=1)
        report[s] = {
            "shared_source_names_with_train": len(names[s] & names["train"]),
            "near_duplicates_of_train": int((nearest <= NEAR_DUP_BITS).sum()),
            "near_duplicate_fraction": round(float((nearest <= NEAR_DUP_BITS).mean()), 3),
            "nearest_train_distance_median": float(np.median(nearest)),
        }
    dvt = (hashes["valid"][:, None, :] != hashes["test"][None, :, :]).sum(axis=2).min(axis=1)
    report["valid_vs_test_near_duplicates"] = int((dvt <= NEAR_DUP_BITS).sum())
    report["shared_source_names_valid_test"] = len(names["valid"] & names["test"])

    out = REPO / "results" / "split_leakage.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
