"""Resolution comparison (imgsz 640 vs 1280) for the CS117 final project.

This is the "own method" result that answers the second half of our research
question: does raising the input resolution reduce the misses?

For every ground-truth box we record whether the detector matched it at 640 and
at 1280 (same matching rules as the baseline). That lets us report, per class:

    - matched @640, matched @1280, recall at each
    - misses FIXED      : missed @640 but matched @1280   (the hoped-for effect)
    - misses INTRODUCED : matched @640 but missed @1280    (errors the bump breaks)
    - false positives @640 vs @1280                        (precision-side change)

Reporting both "fixed" and "introduced" (not just the net) is the proposal-feedback
fix. Note "ball misses" is essentially the `tiny_ball` category from the taxonomy,
so the ball row is the direct test of the "objects too small" hypothesis.

Usage:
    python3 src/compare_resolution.py --split valid --out results/resolution_compare_valid.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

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


def matched_gt_flags(gt_boxes, pred_boxes, iou_thr):
    """Greedy one-to-one matching. Returns (matched_flags, num_false_positives)
    where matched_flags[i] is True if gt_boxes[i] got a detection."""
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
    flags = [gi in used_gt for gi in range(len(gt_boxes))]
    fp = len(pred_boxes) - len(used_pred)
    return flags, fp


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


def main() -> None:
    ap = argparse.ArgumentParser(description="imgsz 640 vs 1280 comparison")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--low", type=int, default=640)
    ap.add_argument("--high", type=int, default=1280)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    names = load_class_names(args.data / "data.yaml")
    split_dir = resolve_split_dir(args.data, args.split)
    img_dir, lbl_dir = split_dir / "images", split_dir / "labels"
    image_paths = sorted(p for p in img_dir.iterdir()
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not image_paths:
        raise FileNotFoundError(f"No images in {img_dir}")

    model = YOLO(args.weights)
    thr = {"person": IOU_PERSON, "ball": IOU_BALL}

    # Per class: confusion between the two resolutions over ground-truth boxes,
    # plus false-positive totals at each resolution.
    stat = {g: {"gt": 0,
                "hit_low": 0, "hit_high": 0,
                "fixed": 0, "introduced": 0,
                "miss_both": 0, "hit_both": 0,
                "fp_low": 0, "fp_high": 0}
            for g in ("person", "ball")}

    print(f"Comparing imgsz {args.low} vs {args.high} on '{split_dir.name}' "
          f"({len(image_paths)} images, conf={args.conf}) ...")
    for idx, img_path in enumerate(image_paths, 1):
        res_low = model.predict(source=str(img_path), imgsz=args.low,
                                conf=args.conf, verbose=False)[0]
        res_high = model.predict(source=str(img_path), imgsz=args.high,
                                 conf=args.conf, verbose=False)[0]
        img_h, img_w = res_low.orig_shape
        gts = read_yolo_labels(lbl_dir / (img_path.stem + ".txt"), img_w, img_h, names)
        p_low = preds_by_group(res_low)
        p_high = preds_by_group(res_high)

        for g in ("person", "ball"):
            flags_low, fp_low = matched_gt_flags(gts[g], p_low[g], thr[g])
            flags_high, fp_high = matched_gt_flags(gts[g], p_high[g], thr[g])
            s = stat[g]
            s["gt"] += len(gts[g])
            s["fp_low"] += fp_low
            s["fp_high"] += fp_high
            for lo, hi in zip(flags_low, flags_high):
                s["hit_low"] += lo
                s["hit_high"] += hi
                if lo and hi:
                    s["hit_both"] += 1
                elif not lo and hi:
                    s["fixed"] += 1
                elif lo and not hi:
                    s["introduced"] += 1
                else:
                    s["miss_both"] += 1

        if idx % 25 == 0 or idx == len(image_paths):
            print(f"  {idx}/{len(image_paths)} images done")

    def recall(s, key):
        return round(s[key] / s["gt"], 4) if s["gt"] else 0.0

    summary = {
        "model": args.weights, "split": split_dir.name,
        "num_images": len(image_paths), "conf": args.conf,
        "imgsz_low": args.low, "imgsz_high": args.high,
        "iou_thresholds": {"person": IOU_PERSON, "ball": IOU_BALL},
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for g in ("person", "ball"):
        s = stat[g]
        miss_low = s["gt"] - s["hit_low"]
        summary[g] = {
            **s,
            "recall_low": recall(s, "hit_low"),
            "recall_high": recall(s, "hit_high"),
            "misses_low": miss_low,
            "pct_of_low_misses_fixed": round(s["fixed"] / miss_low, 4) if miss_low else 0.0,
        }

    out_path = (args.out or (REPO_ROOT / "results" / f"resolution_compare_{split_dir.name}.json")).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n============== RESOLUTION COMPARISON (Table 2) ==============")
    print(f"  split: {split_dir.name} | images: {summary['num_images']} | "
          f"conf: {args.conf} | {args.low} vs {args.high}")
    for g in ("person", "ball"):
        s = summary[g]
        print(f"\n  {g.upper()}  (gt={s['gt']})")
        print(f"    recall    {args.low}: {s['recall_low']*100:5.1f}%   "
              f"{args.high}: {s['recall_high']*100:5.1f}%")
        print(f"    misses @{args.low}: {s['misses_low']}  ->  "
              f"fixed @{args.high}: {s['fixed']}  "
              f"({s['pct_of_low_misses_fixed']*100:.1f}% of them)")
        print(f"    misses INTRODUCED @{args.high} (were hit @{args.low}): {s['introduced']}")
        print(f"    false positives   {args.low}: {s['fp_low']}   {args.high}: {s['fp_high']}")
    print(f"\n  saved -> {out_path.relative_to(REPO_ROOT)}")
    print("============================================================")


if __name__ == "__main__":
    main()
