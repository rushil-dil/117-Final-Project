"""Dump individual detection errors for the CS117 error taxonomy (Team 7).

The baseline script (evaluate_baseline.py) only reports aggregate counts. For the
failure-taxonomy (Archetype 5) we need to look at each mistake one at a time and
sort it into a category. This script re-runs the same detector + matching, then
for every error it:

    - saves a cropped image of the mistake (box drawn in red, with context), and
    - writes a row to a CSV manifest with a blank `category` column to fill in.

Two kinds of error (same definitions as the baseline):
    - miss            = a labelled object the detector did NOT find (hurts recall)
    - false_positive  = a detection with no matching label (a phantom object)

Usage:
    # dump every error on the dev split at imgsz 640
    python3 src/dump_errors.py --split valid

    # dump a reproducible random sample of 150 errors (defined sampling procedure)
    python3 src/dump_errors.py --split valid --sample 150 --seed 117

Outputs (default under results/errors_<split>_<imgsz>/):
    crops/<error_id>.jpg   one image per error
    errors.csv             one row per error; fill in the `category` column

The matching logic is identical to evaluate_baseline.py (imported from it), so the
set of errors here is exactly the misses / false positives counted by the baseline.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

# Reuse the baseline's data loading + matching so the error set matches exactly.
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


def match_with_indices(
    gt_boxes: list[list[float]],
    pred_boxes: list[list[float]],
    iou_thr: float,
) -> tuple[set[int], set[int]]:
    """Same greedy one-to-one matching as the baseline, but return WHICH boxes
    went unmatched: (miss_gt_indices, false_positive_pred_indices)."""
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pr in enumerate(pred_boxes):
            score = iou(gt, pr)
            if score >= iou_thr:
                pairs.append((score, gi, pi))
    pairs.sort(reverse=True)  # highest IoU first
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for _score, gi, pi in pairs:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
    miss_gt = {gi for gi in range(len(gt_boxes)) if gi not in used_gt}
    fp_pred = {pi for pi in range(len(pred_boxes)) if pi not in used_pred}
    return miss_gt, fp_pred


def save_crop(img: Image.Image, box: list[float], out_path: Path) -> None:
    """Save a padded crop around `box` with the box drawn in red for context."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    pad = max(bw, bh) * 0.75
    pad = max(pad, 30.0)  # always show some context, even for a tiny ball
    W, H = img.size
    cx1 = max(0, int(x1 - pad))
    cy1 = max(0, int(y1 - pad))
    cx2 = min(W, int(x2 + pad))
    cy2 = min(H, int(y2 + pad))
    crop = img.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    draw = ImageDraw.Draw(crop)
    # box coordinates relative to the crop origin
    draw.rectangle(
        [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1],
        outline=(255, 0, 0),
        width=2,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump detection errors for the taxonomy")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", default="valid", help="train / valid / test")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=None,
                        help="output dir (default: results/errors_<split>_<imgsz>/)")
    parser.add_argument("--sample", type=int, default=None,
                        help="if set, keep a random sample of this many errors")
    parser.add_argument("--seed", type=int, default=117,
                        help="random seed for --sample (keeps the sample reproducible)")
    args = parser.parse_args()

    data_root = args.data
    names = load_class_names(data_root / "data.yaml")
    split_dir = resolve_split_dir(data_root, args.split)
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"

    image_paths = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {img_dir}")

    out_dir = (args.out or (REPO_ROOT / "results" / f"errors_{split_dir.name}_{args.imgsz}")).resolve()
    crops_dir = out_dir / "crops"

    model = YOLO(args.weights)
    print(f"Scanning {len(image_paths)} images from '{split_dir.name}' "
          f"at imgsz={args.imgsz}, conf={args.conf} for errors ...")

    # First pass: collect every error as a record (crop drawn later, after sampling).
    errors: list[dict] = []
    for idx, img_path in enumerate(image_paths, 1):
        result = model.predict(
            source=str(img_path), imgsz=args.imgsz, conf=args.conf, verbose=False
        )[0]
        img_h, img_w = result.orig_shape

        preds = {"person": [], "ball": []}
        confs = {"person": [], "ball": []}
        for box in result.boxes:
            cls_id = int(box.cls.item())
            xyxy = box.xyxy[0].tolist()
            conf = float(box.conf.item())
            if cls_id == COCO_PERSON:
                preds["person"].append(xyxy)
                confs["person"].append(conf)
            elif cls_id == COCO_SPORTS_BALL:
                preds["ball"].append(xyxy)
                confs["ball"].append(conf)

        label_path = lbl_dir / (img_path.stem + ".txt")
        gts = read_yolo_labels(label_path, img_w, img_h, names)

        for group, iou_thr in (("person", IOU_PERSON), ("ball", IOU_BALL)):
            miss_gt, fp_pred = match_with_indices(gts[group], preds[group], iou_thr)
            for gi in sorted(miss_gt):
                box = gts[group][gi]
                errors.append({
                    "image": img_path.name,
                    "type": "miss",
                    "group": group,
                    "conf": "",
                    "box": box,
                })
            for pi in sorted(fp_pred):
                box = preds[group][pi]
                errors.append({
                    "image": img_path.name,
                    "type": "false_positive",
                    "group": group,
                    "conf": round(confs[group][pi], 4),
                    "box": box,
                })

        if idx % 25 == 0 or idx == len(image_paths):
            print(f"  {idx}/{len(image_paths)} images scanned "
                  f"({len(errors)} errors so far)")

    total_found = len(errors)
    if args.sample is not None and args.sample < total_found:
        rng = random.Random(args.seed)
        errors = rng.sample(errors, args.sample)
        # keep a stable, readable order after sampling
        errors.sort(key=lambda e: (e["image"], e["type"], e["group"]))
        print(f"Sampled {len(errors)} of {total_found} errors (seed={args.seed}).")

    # Second pass: draw crops (re-open each needed image once) and write the CSV.
    img_cache: dict[str, Image.Image] = {}
    csv_path = out_dir / "errors.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "error_id", "split", "image", "type", "group", "conf",
            "x1", "y1", "x2", "y2", "width_px", "height_px", "area_px",
            "crop_file", "category", "notes",
        ])
        for i, e in enumerate(errors, 1):
            error_id = f"{split_dir.name}_{i:04d}"
            if e["image"] not in img_cache:
                img_cache[e["image"]] = Image.open(img_dir / e["image"]).convert("RGB")
            img = img_cache[e["image"]]
            box = e["box"]
            crop_rel = f"crops/{error_id}.jpg"
            save_crop(img, box, out_dir / crop_rel)
            x1, y1, x2, y2 = box
            w_px, h_px = x2 - x1, y2 - y1
            writer.writerow([
                error_id, split_dir.name, e["image"], e["type"], e["group"], e["conf"],
                round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                round(w_px, 1), round(h_px, 1), round(w_px * h_px, 1),
                crop_rel, "", "",
            ])

    print("\n==================== ERRORS DUMPED =====================")
    print(f"  split: {split_dir.name}  |  imgsz: {args.imgsz}  |  conf: {args.conf}")
    by = {}
    for e in errors:
        by[(e["type"], e["group"])] = by.get((e["type"], e["group"]), 0) + 1
    for (t, g), n in sorted(by.items()):
        print(f"  {t:15s} {g:6s}  {n}")
    print(f"  total errors written: {len(errors)}"
          + (f" (sampled from {total_found})" if args.sample and args.sample < total_found else ""))
    print(f"  crops -> {crops_dir}")
    print(f"  manifest -> {csv_path}")
    print("  Next: open errors.csv, look at each crop, fill in the `category` column.")
    print("========================================================")


if __name__ == "__main__":
    main()
