"""Error taxonomy + resolution comparison for CS117 final project (Team 7).

This is our "own method" on top of the baseline in evaluate_baseline.py:

  1. Run pretrained YOLO11n at several input sizes (default 640 = baseline, 1280).
  2. Match detections to labels exactly like the baseline (greedy, IoU >= 0.5
     person / >= 0.3 ball, conf >= 0.25).
  3. Put every miss (unmatched label) and every false positive into ONE error
     category, using a fixed priority rule (first rule that fires wins), so the
     categories never overlap.
  4. Compare input sizes object-by-object: which misses a larger input FIXES and
     which new misses it INTRODUCES, per category, plus overall recall / FP and a
     bootstrap 95% CI over images for the recall change.

Miss categories (priority order; first match wins)
  person:  wrong_class > localization > occluded > edge > small > other
  ball:    wrong_class > localization > near_player > edge > tiny > other

    wrong_class   a detection of a *different* COCO class (conf >= 0.25) overlaps
                  the label at the match IoU threshold
    localization  a same-class detection (conf >= 0.25) overlaps the label with
                  0.1 <= IoU < match threshold: the object was found, box is off
    occluded      >= 30% of the person's box is covered by other labelled people
    near_player   the ball box touches a labelled person box (padded by the ball's
                  own size): ball at a player's feet / in a challenge
    edge          the box touches the image border (cut off by the frame)
    small / tiny  person box height < SMALL_PERSON_H px, ball box side < TINY_BALL_PX
                  px (in original image pixels)
    other         none of the above: an isolated, uncut, normal-size object that
                  the model still missed

  Every miss also gets a "sub_threshold" flag: the model did put a same-class box
  on it (IoU >= match threshold) but with confidence in [0.01, 0.25).

False-positive categories (priority order)
    duplicate     overlaps (>= match IoU) a label that another detection already
                  matched: a second box on the same object
    localization  overlaps a label with 0.1 <= IoU < match threshold
    background    overlaps no label: background or an unlabelled person
                  (spectator, coach, ball boy, ...)

Thresholds below were fixed on the valid (dev) split and frozen before the test
split was evaluated.

Usage:
    python3 src/analyze_errors.py --split valid --imgsz 640 1280
    python3 src/analyze_errors.py --split test  --imgsz 640 1280   # once, at the end

Writes, under results/taxonomy/:
    <split>_gt_<imgsz>.csv     one row per labelled object (hit or miss + category)
    <split>_fp_<imgsz>.csv     one row per false positive (+ category)
    <split>_summary.json       counts, recall, categories, fixed/introduced, CI
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ultralytics import YOLO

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

GROUPS = ("person", "ball")
IOU_THR = {"person": IOU_PERSON, "ball": IOU_BALL}
COCO_ID = {"person": COCO_PERSON, "ball": COCO_SPORTS_BALL}

SCORE_CONF = 0.25  # operating point (same as baseline)
LOW_CONF = 0.01    # also keep sub-threshold boxes to flag "seen but under-confident"

# ---- taxonomy thresholds (frozen on valid before touching test) -------------
LOC_IOU_MIN = 0.1       # below this a nearby box is not "the same object, box off"
OCCLUSION_FRAC = 0.3    # fraction of a person box covered by other person boxes
EDGE_PX = 2.0           # box within this many px of the border = cut off
SMALL_PERSON_H = 50.0   # person box height (px) below this = small/distant (~bottom 10% on valid)
TINY_BALL_PX = 12.0     # ball box max side (px) below this = tiny (~bottom 8% on valid)

MISS_ORDER = {
    "person": ["wrong_class", "localization", "occluded", "edge", "small", "other"],
    "ball": ["wrong_class", "localization", "near_player", "edge", "tiny", "other"],
}
FP_ORDER = ["duplicate", "localization", "background"]


# ---------------------------------------------------------------- geometry ---
def covered_fraction(box: list[float], others: list[list[float]]) -> float:
    """Fraction of `box` area covered by the union of `others` (raster approx)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0 or not others:
        return 0.0
    n = 32  # 32x32 sample grid over the box is plenty for a 30% threshold
    xs = x1 + (np.arange(n) + 0.5) * w / n
    ys = y1 + (np.arange(n) + 0.5) * h / n
    gx, gy = np.meshgrid(xs, ys)
    covered = np.zeros_like(gx, dtype=bool)
    for ox1, oy1, ox2, oy2 in others:
        covered |= (gx >= ox1) & (gx <= ox2) & (gy >= oy1) & (gy <= oy2)
    return float(covered.mean())


def boxes_touch(a: list[float], b: list[float], pad: float = 0.0) -> bool:
    return not (a[2] < b[0] - pad or a[0] > b[2] + pad or
                a[3] < b[1] - pad or a[1] > b[3] + pad)


def at_edge(box: list[float], img_w: int, img_h: int) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= img_w - EDGE_PX or y2 >= img_h - EDGE_PX


def match_pairs(gt_boxes, pred_boxes, iou_thr) -> dict[int, int]:
    """Greedy one-to-one matching, highest IoU first (identical to the baseline's
    match_group, but returns the gt -> pred assignment)."""
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pr in enumerate(pred_boxes):
            s = iou(gt, pr)
            if s >= iou_thr:
                pairs.append((s, gi, pi))
    pairs.sort(reverse=True)
    used_pred: set[int] = set()
    assign: dict[int, int] = {}
    for _, gi, pi in pairs:
        if gi in assign or pi in used_pred:
            continue
        assign[gi] = pi
        used_pred.add(pi)
    return assign


# ------------------------------------------------------------ per image ------
def analyse_image(gts, preds, img_w, img_h):
    """gts: {'person': [box], 'ball': [box]}
    preds: list of (cls_id, conf, box) at conf >= LOW_CONF (all classes)
    Returns (gt_rows, fp_rows) for this image at this imgsz."""
    gt_rows, fp_rows = [], []
    for group in GROUPS:
        thr = IOU_THR[group]
        cid = COCO_ID[group]
        same_hi = [p[2] for p in preds if p[0] == cid and p[1] >= SCORE_CONF]
        same_hi_conf = [p[1] for p in preds if p[0] == cid and p[1] >= SCORE_CONF]
        same_lo = [p[2] for p in preds if p[0] == cid and LOW_CONF <= p[1] < SCORE_CONF]
        other_hi = [p[2] for p in preds
                    if p[0] not in (COCO_PERSON, COCO_SPORTS_BALL) and p[1] >= SCORE_CONF]
        g_boxes = gts[group]
        assign = match_pairs(g_boxes, same_hi, thr)

        for gi, box in enumerate(g_boxes):
            w, h = box[2] - box[0], box[3] - box[1]
            best_same = max((iou(box, p) for p in same_hi), default=0.0)
            sub_thr = any(iou(box, p) >= thr for p in same_lo)
            others = [b for j, b in enumerate(gts["person"])
                      if not (group == "person" and j == gi)]
            occl = covered_fraction(box, others) if group == "person" else 0.0
            near = (group == "ball" and
                    any(boxes_touch(box, pb, pad=max(w, h)) for pb in gts["person"]))
            edge = at_edge(box, img_w, img_h)
            matched = gi in assign

            if matched:
                cat = "hit"
            else:
                checks = {
                    "wrong_class": any(iou(box, p) >= thr for p in other_hi),
                    "localization": LOC_IOU_MIN <= best_same < thr,
                    "occluded": occl >= OCCLUSION_FRAC,
                    "near_player": near,
                    "edge": edge,
                    "small": h < SMALL_PERSON_H,
                    "tiny": max(w, h) < TINY_BALL_PX,
                    "other": True,
                }
                cat = next(c for c in MISS_ORDER[group] if checks[c])

            gt_rows.append({
                "group": group, "gt_id": gi,
                "x1": round(box[0], 1), "y1": round(box[1], 1),
                "x2": round(box[2], 1), "y2": round(box[3], 1),
                "w": round(w, 1), "h": round(h, 1),
                "matched": int(matched), "category": cat,
                "best_iou_same": round(best_same, 3),
                "sub_threshold": int(sub_thr and not matched),
                "occluded_frac": round(occl, 3), "at_edge": int(edge),
                "near_player": int(near),
            })

        matched_preds = set(assign.values())
        for pi, pbox in enumerate(same_hi):
            if pi in matched_preds:
                continue
            ious = [iou(pbox, g) for g in g_boxes]
            best = max(ious, default=0.0)
            if best >= thr:  # overlaps a label that something else already took
                cat = "duplicate"
            elif best >= LOC_IOU_MIN:
                cat = "localization"
            else:
                cat = "background"
            fp_rows.append({
                "group": group,
                "x1": round(pbox[0], 1), "y1": round(pbox[1], 1),
                "x2": round(pbox[2], 1), "y2": round(pbox[3], 1),
                "conf": round(same_hi_conf[pi], 3), "best_iou_gt": round(best, 3),
                "category": cat,
            })
    return gt_rows, fp_rows


# ------------------------------------------------------------ summaries ------
def summarise(gt_rows, fp_rows):
    out = {}
    for group in GROUPS:
        g = [r for r in gt_rows if r["group"] == group]
        f = [r for r in fp_rows if r["group"] == group]
        misses = [r for r in g if not r["matched"]]
        n_match = sum(r["matched"] for r in g)
        out[group] = {
            "gt": len(g), "matched": n_match, "misses": len(misses), "fp": len(f),
            "recall": round(n_match / len(g), 4) if g else 0.0,
            "miss_categories": {c: sum(r["category"] == c for r in misses)
                                for c in MISS_ORDER[group]},
            "miss_sub_threshold": {c: sum(r["sub_threshold"] for r in misses
                                          if r["category"] == c)
                                   for c in MISS_ORDER[group]},
            "fp_categories": {c: sum(r["category"] == c for r in f) for c in FP_ORDER},
        }
    return out


def compare(base_rows, new_rows, rng_seed=0, n_boot=2000):
    """Object-level fixed / introduced between two input sizes, per category,
    plus an image-level bootstrap CI for the recall change."""
    key = lambda r: (r["image"], r["group"], r["gt_id"])
    base = {key(r): r for r in base_rows}
    new = {key(r): r for r in new_rows}
    out = {}
    rng = np.random.default_rng(rng_seed)
    for group in GROUPS:
        keys = [k for k in base if k[1] == group]
        fixed = {c: 0 for c in MISS_ORDER[group]}
        introduced = {c: 0 for c in MISS_ORDER[group]}
        for k in keys:
            b, n = base[k], new[k]
            if not b["matched"] and n["matched"]:
                fixed[b["category"]] += 1       # category it had at the base size
            elif b["matched"] and not n["matched"]:
                introduced[n["category"]] += 1  # category it has at the new size
        # image-level bootstrap of recall(new) - recall(base)
        images = sorted({k[0] for k in keys})
        per_img = {im: [0, 0, 0] for im in images}  # gt, base_hit, new_hit
        for k in keys:
            per_img[k[0]][0] += 1
            per_img[k[0]][1] += base[k]["matched"]
            per_img[k[0]][2] += new[k]["matched"]
        arr = np.array([per_img[im] for im in images], dtype=float)
        diffs = []
        for _ in range(n_boot):
            s = arr[rng.integers(0, len(arr), len(arr))].sum(axis=0)
            if s[0] > 0:
                diffs.append((s[2] - s[1]) / s[0])
        lo, hi = np.percentile(diffs, [2.5, 97.5]) if diffs else (0.0, 0.0)
        tot = arr.sum(axis=0)
        out[group] = {
            "fixed": fixed, "introduced": introduced,
            "fixed_total": sum(fixed.values()),
            "introduced_total": sum(introduced.values()),
            "recall_change": round((tot[2] - tot[1]) / tot[0], 4) if tot[0] else 0.0,
            "recall_change_ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
    return out


# ------------------------------------------------------------------ main -----
def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO11n error taxonomy + resolution comparison")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 1280],
                    help="input sizes; the first one is the baseline for fixed/introduced")
    ap.add_argument("--device", default="cpu",
                    help="cpu (default, matches the baseline run) / mps / 0")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "taxonomy")
    args = ap.parse_args()

    names = load_class_names(args.data / "data.yaml")
    split_dir = resolve_split_dir(args.data, args.split)
    img_paths = sorted(p for p in (split_dir / "images").iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    model = YOLO(args.weights)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = {s: ([], []) for s in args.imgsz}
    print(f"{len(img_paths)} images from '{split_dir.name}', imgsz={args.imgsz}, "
          f"device={args.device}")
    for idx, path in enumerate(img_paths, 1):
        for s in args.imgsz:
            res = model.predict(source=str(path), imgsz=s, conf=LOW_CONF,
                                device=args.device, verbose=False)[0]
            img_h, img_w = res.orig_shape
            preds = [(int(b.cls.item()), float(b.conf.item()), b.xyxy[0].tolist())
                     for b in res.boxes]
            gts = read_yolo_labels(split_dir / "labels" / (path.stem + ".txt"),
                                   img_w, img_h, names)
            g_rows, f_rows = analyse_image(gts, preds, img_w, img_h)
            for r in g_rows + f_rows:
                r.update({"image": path.name, "img_w": img_w, "img_h": img_h})
            rows[s][0].extend(g_rows)
            rows[s][1].extend(f_rows)
        if idx % 25 == 0 or idx == len(img_paths):
            print(f"  {idx}/{len(img_paths)}")

    for s, (g_rows, f_rows) in rows.items():
        for kind, data in (("gt", g_rows), ("fp", f_rows)):
            path = args.out_dir / f"{split_dir.name}_{kind}_{s}.csv"
            if not data:
                path.write_text("")
                continue
            cols = ["image", "img_w", "img_h"] + [k for k in data[0]
                                                   if k not in ("image", "img_w", "img_h")]
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(data)

    base = args.imgsz[0]
    summary = {
        "model": args.weights, "dataset": args.data.name, "split": split_dir.name,
        "num_images": len(img_paths), "conf": SCORE_CONF,
        "iou_thresholds": IOU_THR, "device": args.device,
        "taxonomy_thresholds": {
            "loc_iou_min": LOC_IOU_MIN, "occlusion_frac": OCCLUSION_FRAC,
            "edge_px": EDGE_PX, "small_person_h": SMALL_PERSON_H,
            "tiny_ball_px": TINY_BALL_PX,
        },
        "miss_priority": MISS_ORDER, "fp_priority": FP_ORDER,
        "by_imgsz": {str(s): summarise(*rows[s]) for s in args.imgsz},
        "comparisons": {f"{base}->{s}": compare(rows[base][0], rows[s][0])
                        for s in args.imgsz[1:]},
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = args.out_dir / f"{split_dir.name}_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    print("\n================ ERROR TAXONOMY ================")
    for s in args.imgsz:
        print(f"-- imgsz {s}")
        for g in GROUPS:
            d = summary["by_imgsz"][str(s)][g]
            print(f"  {g:6s} recall {d['recall']*100:5.1f}% ({d['matched']}/{d['gt']})"
                  f"  misses {d['misses']}  FP {d['fp']}")
            print(f"         misses: {d['miss_categories']}")
            print(f"         FPs:    {d['fp_categories']}")
    for k, c in summary["comparisons"].items():
        print(f"-- {k}")
        for g in GROUPS:
            d = c[g]
            print(f"  {g:6s} fixed {d['fixed_total']}  introduced {d['introduced_total']}"
                  f"  recall change {d['recall_change']*100:+.1f} pts "
                  f"(95% CI {d['recall_change_ci95'][0]*100:+.1f}..{d['recall_change_ci95'][1]*100:+.1f})")
    print(f"saved -> {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
