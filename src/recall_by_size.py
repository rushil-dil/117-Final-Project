"""Recall vs object size (pixel height), per class and per resolution.

Produces the plot our proposal promised: recall on the y-axis, object pixel-height
bin on the x-axis, with separate lines for person and ball at imgsz 640 and 1280.
This is the visual that shows "the smaller the object, the more the detector misses
it" and ties the taxonomy (occlusion/tiny-ball) to the resolution result together.

For each ground-truth box we record its pixel height and whether it was matched at
640 and at 1280 (same greedy IoU matching as the baseline), then compute recall
within height bins.

Encoding (per the dataviz method): class = color (Okabe-Ito CVD-safe blue /
vermillion), resolution = line style (640 solid, 1280 dashed). One y-axis (recall).

Usage:
    python3 src/recall_by_size.py --split valid
Outputs:
    results/recall_by_size_<split>.csv   binned recall table
    results/recall_by_size_<split>.png   the plot
    results/recall_by_size_<split>.boxes.csv  per-GT-box data (height + match flags)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate_baseline import (
    COCO_PERSON,
    COCO_SPORTS_BALL,
    DEFAULT_DATA,
    IOU_BALL,
    IOU_PERSON,
    REPO_ROOT,
    iou,
    load_class_names,
    read_yolo_labels,
    resolve_split_dir,
)
from ultralytics import YOLO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colorblind-safe hues: person = blue, ball = vermillion.
COLOR = {"person": "#0072B2", "ball": "#D55E00"}
STYLE = {640: "-", 1280: "--"}
INK = "#222222"
MUTED = "#666666"
GRID = "#DDDDDD"

# Height-bin edges in pixels. Chosen so people spread across bins and the (always
# tiny) ball lands in the smallest ones.
BIN_EDGES = [0, 20, 30, 45, 65, 90, np.inf]

# Bins with fewer than this many ground-truth boxes are too noisy to plot as a
# recall point (e.g. n=2), so we drop them from the lines but keep them in the CSV.
MIN_N = 10


def matched_gt_flags(gt_boxes, pred_boxes, iou_thr):
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pr in enumerate(pred_boxes):
            s = iou(gt, pr)
            if s >= iou_thr:
                pairs.append((s, gi, pi))
    pairs.sort(reverse=True)
    used_gt, used_pred = set(), set()
    for _s, gi, pi in pairs:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
    return [gi in used_gt for gi in range(len(gt_boxes))]


def preds_by_group(result):
    preds = {"person": [], "ball": []}
    for box in result.boxes:
        cls_id = int(box.cls.item())
        xyxy = box.xyxy[0].tolist()
        if cls_id == COCO_PERSON:
            preds["person"].append(xyxy)
        elif cls_id == COCO_SPORTS_BALL:
            preds["ball"].append(xyxy)
    return preds


def bin_label(lo, hi):
    if np.isinf(hi):
        return f"{int(lo)}+"
    return f"{int(lo)}-{int(hi)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--low", type=int, default=640)
    ap.add_argument("--high", type=int, default=1280)
    args = ap.parse_args()

    names = load_class_names(args.data / "data.yaml")
    split_dir = resolve_split_dir(args.data, args.split)
    img_dir, lbl_dir = split_dir / "images", split_dir / "labels"
    image_paths = sorted(p for p in img_dir.iterdir()
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    model = YOLO(args.weights)
    thr = {"person": IOU_PERSON, "ball": IOU_BALL}

    # Per-box records: (group, height_px, hit_low, hit_high)
    boxes = []
    print(f"Measuring recall vs size on '{split_dir.name}' "
          f"({len(image_paths)} images) at {args.low} & {args.high} ...")
    for idx, img_path in enumerate(image_paths, 1):
        r_low = model.predict(source=str(img_path), imgsz=args.low,
                              conf=args.conf, verbose=False)[0]
        r_high = model.predict(source=str(img_path), imgsz=args.high,
                               conf=args.conf, verbose=False)[0]
        img_h, img_w = r_low.orig_shape
        gts = read_yolo_labels(lbl_dir / (img_path.stem + ".txt"), img_w, img_h, names)
        p_low, p_high = preds_by_group(r_low), preds_by_group(r_high)
        for g in ("person", "ball"):
            f_low = matched_gt_flags(gts[g], p_low[g], thr[g])
            f_high = matched_gt_flags(gts[g], p_high[g], thr[g])
            for box, lo, hi in zip(gts[g], f_low, f_high):
                height = box[3] - box[1]
                boxes.append((g, height, int(lo), int(hi)))
        if idx % 25 == 0 or idx == len(image_paths):
            print(f"  {idx}/{len(image_paths)} done")

    # Save per-box data.
    boxes_csv = REPO_ROOT / "results" / f"recall_by_size_{split_dir.name}.boxes.csv"
    boxes_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(boxes_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "height_px", f"hit_{args.low}", f"hit_{args.high}"])
        for g, h, lo, hi in boxes:
            w.writerow([g, round(h, 1), lo, hi])

    # Bin and compute recall per (group, resolution).
    arr = {g: np.array([(h, lo, hi) for gg, h, lo, hi in boxes if gg == g],
                       dtype=float).reshape(-1, 3) for g in ("person", "ball")}
    n_bins = len(BIN_EDGES) - 1
    labels = [bin_label(BIN_EDGES[i], BIN_EDGES[i + 1]) for i in range(n_bins)]

    table_rows = []
    series = {}   # (group, res) -> list of recall (or nan, if n<MIN_N) per bin
    counts = {}   # (group, res) -> list of n per bin
    for g in ("person", "ball"):
        data = arr[g]
        heights = data[:, 0] if len(data) else np.array([])
        which = np.digitize(heights, BIN_EDGES[1:-1]) if len(data) else np.array([])
        for res, col in ((args.low, 1), (args.high, 2)):
            recalls, ns = [], []
            for b in range(n_bins):
                mask = which == b
                n = int(mask.sum())
                ns.append(n)
                hits = int(data[mask, col].sum()) if n else 0
                table_rows.append([g, res, labels[b], n, hits,
                                   f"{hits/n:.3f}" if n else ""])
                # Only plot bins with enough support; others stay in the CSV only.
                recalls.append(hits / n if n >= MIN_N else np.nan)
            series[(g, res)] = recalls
            counts[(g, res)] = ns

    table_csv = REPO_ROOT / "results" / f"recall_by_size_{split_dir.name}.csv"
    with open(table_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "imgsz", "height_bin_px", "n_gt", "n_matched", "recall"])
        w.writerows(table_rows)

    # Plot.
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(n_bins)
    for (g, res), recalls in series.items():
        y = np.array(recalls, dtype=float) * 100
        ax.plot(x, y, STYLE[res], color=COLOR[g], linewidth=2,
                marker="o", markersize=7,
                label=f"{g} @ {res}")
        # annotate n at the 640 (solid) points so the support is visible
        if res == args.low:
            for xi, yi, n in zip(x, y, counts[(g, res)]):
                if not np.isnan(yi):
                    ax.annotate(f"n={n}", (xi, yi), textcoords="offset points",
                                xytext=(0, 9), ha="center", fontsize=7, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Object height (pixels)", color=INK)
    ax.set_ylabel("Recall (%)", color=INK)
    ax.set_ylim(-3, 103)
    ax.set_title("Recall vs object size — YOLO11n on soccer (valid split)",
                 color=INK, fontsize=12)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    fig.text(0.5, 0.005, f"Bins with fewer than {MIN_N} labelled objects are omitted. "
             "Solid = imgsz 640, dashed = 1280.",
             ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    png = REPO_ROOT / "results" / f"recall_by_size_{split_dir.name}.png"
    fig.savefig(png, dpi=150)

    print("\n============ RECALL VS SIZE ============")
    hdr = f"{'bin(px)':>8s}"
    for g in ("person", "ball"):
        for res in (args.low, args.high):
            hdr += f" {g[:3]}@{res:>4d}"
    print(hdr)
    for b in range(n_bins):
        line = f"{labels[b]:>8s}"
        for g in ("person", "ball"):
            for res in (args.low, args.high):
                v = series[(g, res)][b]
                line += f" {'   -   ' if np.isnan(v) else f'{v*100:6.1f}%'}"
        print(line)
    print(f"\n  table -> {table_csv.relative_to(REPO_ROOT)}")
    print(f"  plot  -> {png.relative_to(REPO_ROOT)}")
    print("========================================")


if __name__ == "__main__":
    main()
