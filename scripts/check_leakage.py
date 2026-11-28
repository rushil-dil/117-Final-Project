"""Check whether the train/valid/test split leaks near-duplicate frames.

Broadcast soccer frames that are close in time are nearly identical. If the dataset
was split by random frame (not by match clip), almost-identical frames can land in
different splits, which inflates dev/test scores. This script checks for that two
ways:

1. Frame-index adjacency. The images are named frame_<N>_jpg.rf.<hash>.jpg, where
   N is the source-video frame index. For each valid/test frame we find the nearest
   frame index in *another* split; a gap smaller than the within-split sampling step
   means two splits hold frames from almost the same moment.

2. Visual near-duplicates. We compute an 8x8 dHash of every image and report
   cross-split pairs whose Hamming distance is small (visually near-identical),
   which catches duplicates even when frame numbers differ.

Usage:
    python3 scripts/check_leakage.py
Writes results/leakage_report.json and prints a summary.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "datasets" / "football-players-ball-ojdzs"
SPLITS = ("train", "valid", "test")
FRAME_RE = re.compile(r"frame_(\d+)_")
DHASH_HAMMING_DUP = 6  # <= this across splits = visual near-duplicate


def frame_number(name: str) -> int | None:
    m = FRAME_RE.search(name)
    return int(m.group(1)) if m else None


def dhash(path: Path, size: int = 8) -> int:
    img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    px = np.asarray(img, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> None:
    # Collect (frame_number, filename) per split.
    per_split = {}
    for s in SPLITS:
        img_dir = DATA / s / "images"
        items = []
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            items.append((frame_number(p.name), p))
        per_split[s] = items

    report: dict = {"splits": {}, "frame_adjacency": {}, "visual_duplicates": {}}

    # --- Frame-index ranges + within-split sampling step ---
    for s in SPLITS:
        nums = sorted(n for n, _ in per_split[s] if n is not None)
        steps = np.diff(nums) if len(nums) > 1 else np.array([])
        report["splits"][s] = {
            "n_images": len(per_split[s]),
            "n_with_frame_id": len(nums),
            "frame_min": int(nums[0]) if nums else None,
            "frame_max": int(nums[-1]) if nums else None,
            "median_step_within_split": int(np.median(steps)) if len(steps) else None,
        }

    # --- Cross-split frame-index adjacency ---
    # For each frame in valid/test, nearest frame index in any OTHER split.
    all_frames = [(n, s) for s in SPLITS for n, _ in per_split[s] if n is not None]
    for target in ("valid", "test"):
        others = sorted(n for n, s in all_frames if s != target)
        others_arr = np.array(others)
        gaps = []
        close = []  # (frame, nearest_other, gap)
        for n, _ in per_split[target]:
            if n is None:
                continue
            idx = np.searchsorted(others_arr, n)
            cands = []
            if idx < len(others_arr):
                cands.append(others_arr[idx])
            if idx > 0:
                cands.append(others_arr[idx - 1])
            nearest = min(cands, key=lambda x: abs(x - n))
            gap = int(abs(nearest - n))
            gaps.append(gap)
            if gap <= 30:  # within ~1 second of a frame in another split
                close.append((int(n), int(nearest), gap))
        gaps_arr = np.array(gaps)
        report["frame_adjacency"][target] = {
            "min_gap_to_other_split": int(gaps_arr.min()) if len(gaps_arr) else None,
            "median_gap_to_other_split": int(np.median(gaps_arr)) if len(gaps_arr) else None,
            "num_within_30_frames": len(close),
            "examples_within_30": sorted(close, key=lambda x: x[2])[:10],
        }

    # --- Visual near-duplicates across splits (dHash) ---
    print("Hashing images ...")
    hashes = {}
    for s in SPLITS:
        for n, p in per_split[s]:
            hashes[(s, p.name)] = dhash(p)
    # Compare every cross-split pair (sizes are small: ~1500 images total).
    keys = list(hashes.keys())
    dup_pairs = []
    for (ka, kb) in combinations(keys, 2):
        if ka[0] == kb[0]:
            continue  # same split
        d = hamming(hashes[ka], hashes[kb])
        if d <= DHASH_HAMMING_DUP:
            dup_pairs.append((d, ka, kb))
    dup_pairs.sort()
    pair_split_counts = defaultdict(int)
    affected = defaultdict(set)
    for d, ka, kb in dup_pairs:
        pair_split_counts[tuple(sorted((ka[0], kb[0])))] += 1
        affected[ka[0]].add(ka[1])
        affected[kb[0]].add(kb[1])
    report["visual_duplicates"] = {
        "dhash_hamming_threshold": DHASH_HAMMING_DUP,
        "total_cross_split_dup_pairs": len(dup_pairs),
        "pairs_by_split_pair": {f"{a}-{b}": c for (a, b), c in pair_split_counts.items()},
        "affected_image_counts": {s: len(affected[s]) for s in SPLITS},
        "examples": [
            {"hamming": d, "a": f"{ka[0]}/{ka[1]}", "b": f"{kb[0]}/{kb[1]}"}
            for d, ka, kb in dup_pairs[:15]
        ],
    }

    out = REPO_ROOT / "results" / "leakage_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    # --- Print summary ---
    print("\n================ SPLIT-LEAKAGE CHECK ================")
    for s in SPLITS:
        r = report["splits"][s]
        print(f"  {s:6s} n={r['n_images']:4d}  frames {r['frame_min']}..{r['frame_max']}"
              f"  median step {r['median_step_within_split']}")
    print("\n  Frame-index nearest neighbour in ANOTHER split:")
    for t in ("valid", "test"):
        a = report["frame_adjacency"][t]
        print(f"    {t:6s} min gap {a['min_gap_to_other_split']:>4}  "
              f"median gap {a['median_gap_to_other_split']:>5}  "
              f"within 30 frames: {a['num_within_30_frames']}")
    vd = report["visual_duplicates"]
    print(f"\n  Visual near-duplicates (dHash Hamming <= {vd['dhash_hamming_threshold']}):")
    print(f"    cross-split duplicate pairs: {vd['total_cross_split_dup_pairs']}")
    for k, c in vd["pairs_by_split_pair"].items():
        print(f"      {k}: {c}")
    print(f"    affected images: {vd['affected_image_counts']}")
    print(f"\n  report -> {out.relative_to(REPO_ROOT)}")
    print("====================================================")


if __name__ == "__main__":
    main()
