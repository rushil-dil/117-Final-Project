"""Statistical significance of the 640 -> 1280 recall change (exact McNemar test).

The resolution comparison (compare_resolution.py) is paired: every ground-truth box
is scored at both resolutions. The right test for a paired change in a yes/no
outcome is McNemar's test, which looks only at the boxes whose outcome changed:

    b = fixed      (missed @640, matched @1280)
    c = introduced (matched @640, missed @1280)

Under the null hypothesis "resolution has no effect on recall", a changed box is
equally likely to go either way, so b ~ Binomial(b + c, 0.5). We use the exact
two-sided binomial p-value (no normal approximation, since the ball counts are small).

We also report a 95% Wilson confidence interval for recall at each resolution.

Input is the per-box file written by recall_by_size.py
(results/recall_by_size_<split>.boxes.csv: group, height_px, hit_640, hit_1280),
so this script needs no dataset download and no model.

Usage:
    python3 src/significance.py --split valid
    python3 src/significance.py --split test

Output: results/significance_<split>.json, plus a printed table.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: 2 * P(X <= min(b, c)), X ~ Bin(b + c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def wilson_ci(hits: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def analyse(rows: list[dict]) -> dict:
    n = len(rows)
    hit_low = sum(int(r["hit_640"]) for r in rows)
    hit_high = sum(int(r["hit_1280"]) for r in rows)
    fixed = sum(1 for r in rows if r["hit_640"] == "0" and r["hit_1280"] == "1")
    introduced = sum(1 for r in rows if r["hit_640"] == "1" and r["hit_1280"] == "0")
    lo_ci = wilson_ci(hit_low, n)
    hi_ci = wilson_ci(hit_high, n)
    p = mcnemar_exact(fixed, introduced)
    return {
        "gt": n,
        "recall_640": round(hit_low / n, 4),
        "recall_640_ci95": [round(lo_ci[0], 4), round(lo_ci[1], 4)],
        "recall_1280": round(hit_high / n, 4),
        "recall_1280_ci95": [round(hi_ci[0], 4), round(hi_ci[1], 4)],
        "recall_change_pts": round(100 * (hit_high - hit_low) / n, 2),
        "fixed": fixed,
        "introduced": introduced,
        "mcnemar_exact_p": round(p, 4),
        "significant_at_0.05": p < 0.05,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="valid", help="valid or test")
    ap.add_argument("--boxes", type=Path, default=None,
                    help="per-box CSV (default results/recall_by_size_<split>.boxes.csv)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output JSON (default results/significance_<split>.json)")
    args = ap.parse_args()

    boxes = args.boxes or RESULTS / f"recall_by_size_{args.split}.boxes.csv"
    out = args.out or RESULTS / f"significance_{args.split}.json"

    with open(boxes, newline="") as f:
        rows = list(csv.DictReader(f))

    report = {
        "split": args.split,
        "source": str(boxes.relative_to(REPO_ROOT)) if boxes.is_relative_to(REPO_ROOT) else str(boxes),
        "test": "exact two-sided McNemar (binomial on discordant boxes), alpha 0.05",
    }
    print(f"{'class':<7} {'n':>5} {'rec@640':>8} {'rec@1280':>9} {'fixed':>6} {'intro':>6} {'p':>7}")
    for group in ("person", "ball"):
        res = analyse([r for r in rows if r["group"] == group])
        report[group] = res
        print(f"{group:<7} {res['gt']:>5} {res['recall_640']:>8.3f} {res['recall_1280']:>9.3f} "
              f"{res['fixed']:>6} {res['introduced']:>6} {res['mcnemar_exact_p']:>7.4f}")

    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
