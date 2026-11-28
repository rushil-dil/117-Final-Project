"""Apply the manual category labels (assigned by reviewing the montage crops)
to the sampled errors, and print the taxonomy tally (draft Table 1).

The LABELS dict maps sample_no -> category, as decided by eyeballing each crop in
results/errors_valid_640/montage/page_*.jpg. Writes labeled_sample.csv and
taxonomy_counts.csv next to sample.csv.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

ERRORS_DIR = Path(__file__).resolve().parents[1] / "results" / "errors_valid_640"

# sample_no -> category  (assigned by looking at montage/page_*.jpg)
LABELS = {
    1: "fp_other", 2: "fp_unlabeled_person", 3: "fp_unlabeled_person",
    4: "fp_unlabeled_person", 5: "fp_unlabeled_person", 6: "fp_duplicate_player",
    7: "fp_unlabeled_person", 8: "fp_unlabeled_person", 9: "fp_unlabeled_person",
    10: "fp_other", 11: "fp_unlabeled_person", 12: "fp_unlabeled_person",
    13: "fp_unlabeled_person", 14: "fp_unlabeled_person", 15: "fp_other",
    16: "fp_unlabeled_person", 17: "fp_unlabeled_person", 18: "fp_unlabeled_person",
    19: "fp_unlabeled_person", 20: "fp_unlabeled_person", 21: "fp_other",
    22: "fp_unlabeled_person", 23: "fp_unlabeled_person", 24: "fp_unlabeled_person",
    25: "fp_unlabeled_person", 26: "fp_unlabeled_person", 27: "fp_unlabeled_person",
    28: "fp_duplicate_player", 29: "fp_duplicate_player", 30: "fp_unlabeled_person",
    31: "fp_unlabeled_person", 32: "fp_duplicate_player", 33: "fp_unlabeled_person",
    34: "fp_duplicate_player", 35: "fp_unlabeled_person", 36: "fp_duplicate_player",
    37: "fp_unlabeled_person", 38: "fp_unlabeled_person", 39: "fp_unlabeled_person",
    40: "fp_unlabeled_person", 41: "fp_unlabeled_person", 42: "fp_unlabeled_person",
    43: "fp_unlabeled_person", 44: "fp_unlabeled_person", 45: "fp_unlabeled_person",
    46: "fp_unlabeled_person", 47: "fp_unlabeled_person", 48: "fp_unlabeled_person",
    49: "fp_unlabeled_person", 50: "fp_unlabeled_person", 51: "fp_duplicate_player",
    52: "fp_duplicate_player", 53: "fp_unlabeled_person", 54: "fp_unlabeled_person",
    55: "fp_unlabeled_person", 56: "fp_other", 57: "fp_unlabeled_person",
    58: "fp_duplicate_player", 59: "fp_unlabeled_person", 60: "fp_unlabeled_person",
    61: "fp_unlabeled_person", 62: "fp_unlabeled_person", 63: "fp_unlabeled_person",
    64: "fp_unlabeled_person", 65: "fp_unlabeled_person", 66: "fp_unlabeled_person",
    67: "fp_unlabeled_person", 68: "fp_unlabeled_person", 69: "fp_unlabeled_person",
    70: "fp_duplicate_player", 71: "fp_duplicate_player", 72: "fp_duplicate_player",
    73: "fp_duplicate_player", 74: "fp_duplicate_player", 75: "fp_duplicate_player",
    76: "fp_unlabeled_person",
    77: "tiny_ball", 78: "tiny_ball", 79: "tiny_ball", 80: "tiny_ball",
    81: "tiny_ball", 82: "tiny_ball", 83: "tiny_ball", 84: "ball_occluded",
    85: "tiny_ball", 86: "tiny_ball", 87: "tiny_ball", 88: "tiny_ball",
    89: "tiny_ball", 90: "ball_occluded",
    91: "tiny_ball", 92: "tiny_ball", 93: "tiny_ball", 94: "ball_occluded",
    95: "tiny_ball", 96: "tiny_ball", 97: "tiny_ball", 98: "tiny_ball",
    99: "tiny_ball", 100: "occluded_player", 101: "occluded_player",
    102: "other_miss", 103: "occluded_player", 104: "occluded_player",
    105: "distant_player",
    106: "occluded_player", 107: "occluded_player", 108: "other_miss",
    109: "occluded_player", 110: "occluded_player", 111: "occluded_player",
    112: "occluded_player", 113: "occluded_player", 114: "occluded_player",
    115: "other_miss", 116: "occluded_player", 117: "occluded_player",
    118: "other_miss", 119: "occluded_player", 120: "occluded_player",
    121: "occluded_player", 122: "occluded_player", 123: "occluded_player",
    124: "other_miss", 125: "occluded_player", 126: "occluded_player",
    127: "occluded_player", 128: "occluded_player", 129: "occluded_player",
    130: "other_miss", 131: "other_miss", 132: "occluded_player",
    133: "occluded_player", 134: "occluded_player", 135: "occluded_player",
    136: "occluded_player", 137: "occluded_player", 138: "occluded_player",
    139: "other_miss", 140: "occluded_player", 141: "occluded_player",
    142: "occluded_player", 143: "occluded_player", 144: "occluded_player",
    145: "occluded_player", 146: "other_miss", 147: "occluded_player",
    148: "occluded_player", 149: "occluded_player", 150: "occluded_player",
}


def main() -> None:
    with open(ERRORS_DIR / "sample.csv") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        r["category"] = LABELS[int(r["sample_no"])]

    out = ERRORS_DIR / "labeled_sample.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Tally overall and by class, plus an example frame per category.
    counts = Counter(r["category"] for r in rows)
    by_group = defaultdict(Counter)
    example = {}
    for r in rows:
        by_group[r["category"]][r["group"]] += 1
        example.setdefault(r["category"], r["image"])

    total = len(rows)
    order = [
        "occluded_player", "tiny_ball", "fp_unlabeled_person", "fp_duplicate_player",
        "other_miss", "ball_occluded", "fp_other", "distant_player", "edge_cutoff",
        "fp_crowd_background",
    ]
    cats = [c for c in order if c in counts] + [c for c in counts if c not in order]

    tally_path = ERRORS_DIR / "taxonomy_counts.csv"
    with open(tally_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "count", "percent", "person", "ball", "example_frame"])
        for c in cats:
            w.writerow([
                c, counts[c], f"{100*counts[c]/total:.1f}",
                by_group[c].get("person", 0), by_group[c].get("ball", 0),
                example[c],
            ])
        w.writerow(["TOTAL", total, "100.0", "", "", ""])

    print(f"Labeled {total} sampled errors -> {out.name}")
    print(f"Taxonomy tally -> {tally_path.name}\n")
    print(f"{'category':22s} {'n':>4s} {'pct':>6s}  {'person':>6s} {'ball':>4s}")
    print("-" * 48)
    for c in cats:
        print(f"{c:22s} {counts[c]:>4d} {100*counts[c]/total:>5.1f}%  "
              f"{by_group[c].get('person',0):>6d} {by_group[c].get('ball',0):>4d}")
    print("-" * 48)
    print(f"{'TOTAL':22s} {total:>4d} 100.0%")


if __name__ == "__main__":
    main()
