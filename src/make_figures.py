"""Figures for the final presentation (CS117 Team 7).

Reads the outputs of analyze_errors.py (results/taxonomy/) and the dataset images,
and writes PNGs to results/figures/:

    taxonomy_<split>.png        misses per error category, 640 vs 1280 (slide 4)
    recall_vs_size_<split>.png  recall vs object height, 640 vs 1280
    examples.png                three dataset frames with their labels (slides 1-2)
    overlay_<image>.png         full frame: found / missed / false positive boxes
    crop_<group>_<cat>_<k>.png  close-ups of individual misses, one per category
    fixed_<k>.png               a 640 miss next to the same object found at 1280

Figures are sized to the slide placeholder they go into, with no text under 18 pt.

Usage:
    python3 src/make_figures.py --split valid
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
from evaluate_baseline import DEFAULT_DATA as DATA  # noqa: E402  (datasets/ or data/sample/)
TAX = REPO / "results" / "taxonomy"
FIG = REPO / "results" / "figures"

# reference palette (dataviz skill): slot 1 blue, slot 2 orange; text tokens
C_BASE, C_NEW = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
# box colours on photos (need to pop on green grass)
BOX_HIT, BOX_MISS, BOX_FP = (40, 220, 90), (235, 40, 40), (255, 170, 0)

LABELS = {
    "wrong_class": "Wrong class",
    "localization": "Box misplaced",
    "occluded": "Occluded",
    "near_player": "At a player's feet",
    "edge": "Cut off at edge",
    "small": "Small (< 50 px)",
    "tiny": "Tiny (< 12 px)",
    "other": "Clear view, missed",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 18, "axes.titlesize": 20,
    "axes.labelsize": 18, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "legend.fontsize": 18, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


# ------------------------------------------------------------- charts --------
def fig_taxonomy(summary, split, base, new):
    order = summary["miss_priority"]
    # sized to the slide's figure box (12.3 x 4.15 in) so 18 pt stays 18 pt
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.15),
                             gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.75})
    for ax, group in zip(axes, ("person", "ball")):
        # categories with <= 1 miss at both sizes are left off the chart (they
        # are still in the summary JSON); keeps the bars readable at 18 pt
        mc = lambda s, c: summary["by_imgsz"][s][group]["miss_categories"][c]
        cats = [c for c in order[group] if max(mc(base, c), mc(new, c)) > 1]
        b = [summary["by_imgsz"][base][group]["miss_categories"][c] for c in cats]
        n = [summary["by_imgsz"][new][group]["miss_categories"][c] for c in cats]
        y = list(range(len(cats)))[::-1]
        h = 0.38
        ax.barh([v + h / 2 + 0.02 for v in y], b, height=h, color=C_BASE,
                label=f"{base} px (baseline)")
        ax.barh([v - h / 2 - 0.02 for v in y], n, height=h, color=C_NEW,
                label=f"{new} px")
        top = max(b + n + [1])
        for yy, bv, nv in zip(y, b, n):
            ax.text(bv + top * 0.02, yy + h / 2 + 0.02, str(bv), va="center",
                    color=INK, fontsize=18)
            ax.text(nv + top * 0.02, yy - h / 2 - 0.02, str(nv), va="center",
                    color=INK, fontsize=18)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[c] for c in cats], fontsize=18, color=INK)
        ax.set_xlim(0, top * 1.22)
        tot_b = summary["by_imgsz"][base][group]["misses"]
        tot_n = summary["by_imgsz"][new][group]["misses"]
        ax.set_title(f"{group.capitalize()}: {tot_b} → {tot_n} misses",
                     loc="left", fontsize=20, fontweight="bold")
        ax.set_xlabel("Missed objects (count)")
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=18, bbox_to_anchor=(0.55, 1.0))
    fig.subplots_adjust(left=0.2, right=0.98, top=0.78, bottom=0.2)
    out = FIG / f"taxonomy_{split}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_recall_vs_size(rows_by_size, split, base, new):
    bins = {"person": [0, 50, 65, 80, 100, 1e9], "ball": [0, 12, 14, 16, 1e9]}
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.6), gridspec_kw={"wspace": 0.3})
    for ax, group in zip(axes, ("person", "ball")):
        edges = bins[group]
        names = [f"<{edges[1]:.0f}"] + [f"{edges[i]:.0f}–{edges[i+1]:.0f}"
                                        for i in range(1, len(edges) - 2)] + \
                [f"≥{edges[-2]:.0f}"]
        counts = None
        for size, color, lab in ((base, C_BASE, f"{base} px (baseline)"),
                                 (new, C_NEW, f"{new} px")):
            rows = [r for r in rows_by_size[size] if r["group"] == group]
            meas = (lambda r: r["h"]) if group == "person" else (lambda r: max(r["w"], r["h"]))
            rec, cnt = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = [r for r in rows if lo <= meas(r) < hi]
                cnt.append(len(sel))
                rec.append(100 * sum(r["matched"] for r in sel) / len(sel) if sel else float("nan"))
            counts = cnt
            ax.plot(range(len(rec)), rec, color=color, linewidth=2.5, marker="o",
                    markersize=9, label=lab)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f"{nm}\nn={c}" for nm, c in zip(names, counts)], fontsize=18)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Recall (%)")
        ax.set_xlabel("Person height (px)" if group == "person" else "Ball size, longest side (px)")
        ax.set_title(group.capitalize(), loc="left")
        ax.grid(axis="y", color=GRID)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].legend(loc="upper left", frameon=False)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.9, bottom=0.3)
    out = FIG / f"recall_vs_size_{split}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ------------------------------------------------------------- photos --------
def font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/System/Library/Fonts/Helvetica.ttc",
              "/Library/Fonts/Arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_box(d, r, color, width):
    d.rectangle([r["x1"], r["y1"], r["x2"], r["y2"]], outline=color, width=width)


def img_path(split, name):
    return DATA / split / "images" / name


def overlay(split, image, gt_rows, fp_rows, out_name, scale=1.0):
    im = Image.open(img_path(split, image)).convert("RGB")
    d = ImageDraw.Draw(im)
    lw = max(2, round(im.width / 400))
    for r in fp_rows:
        if r["image"] == image:
            draw_box(d, r, BOX_FP, lw)
    for r in gt_rows:
        if r["image"] == image:
            draw_box(d, r, BOX_HIT if r["matched"] else BOX_MISS, lw + (0 if r["matched"] else 1))
    if scale != 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    out = FIG / out_name
    im.save(out, quality=92)
    return out


_MODEL = None
_PRED_CACHE: dict = {}


def predictions(split, image, imgsz):
    """Person / ball boxes the model outputs at conf >= 0.25 (for drawing only)."""
    global _MODEL
    k = (split, image, int(imgsz))
    if k not in _PRED_CACHE:
        if _MODEL is None:
            from ultralytics import YOLO
            _MODEL = YOLO(str(REPO / "yolo11n.pt") if (REPO / "yolo11n.pt").exists()
                          else "yolo11n.pt")
        res = _MODEL.predict(str(img_path(split, image)), imgsz=int(imgsz), conf=0.25,
                             device="cpu", verbose=False)[0]
        _PRED_CACHE[k] = [dict(zip(("x1", "y1", "x2", "y2"), b.xyxy[0].tolist()))
                          for b in res.boxes if int(b.cls.item()) in (0, 32)]
    return _PRED_CACHE[k]


def crop_around(split, r, extra_rows=(), min_side=160, out_px=480, color=BOX_MISS,
                preds=()):
    """Close-up of label `r`. Labels: green = found, red = missed.
    Model's own boxes (conf >= 0.25) in white."""
    im = Image.open(img_path(split, r["image"])).convert("RGB")
    d = ImageDraw.Draw(im)
    for p in preds:
        draw_box(d, p, (255, 255, 255), 1)
    for e in extra_rows:
        draw_box(d, e, e.get("_color", BOX_HIT), 2)
    draw_box(d, r, color, 3)
    cx, cy = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
    side = max(min_side, 2.2 * max(r["w"], r["h"]))
    x1 = max(0, min(im.width - side, cx - side / 2))
    y1 = max(0, min(im.height - side, cy - side / 2))
    c = im.crop((x1, y1, x1 + side, y1 + side)).resize((out_px, out_px), Image.LANCZOS)
    return c


def scale_inset(split, gt_rows, name, win=96, zoom=4, out_name="scale.png"):
    """Same-size pixel windows around a player and the ball, enlarged with
    nearest-neighbour so the real pixel count is visible."""
    im = Image.open(img_path(split, name)).convert("RGB")
    rows = [r for r in gt_rows if r["image"] == name]
    ball = next(r for r in rows if r["group"] == "ball")
    people = [r for r in rows if r["group"] == "person"]
    player = min(people, key=lambda r: abs(r["h"] - 70))  # a typical-size player
    tiles = []
    for r in (player, ball):
        cx, cy = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
        x1 = int(max(0, min(im.width - win, cx - win / 2)))
        y1 = int(max(0, min(im.height - win, cy - win / 2)))
        tiles.append(im.crop((x1, y1, x1 + win, y1 + win)).resize(
            (win * zoom, win * zoom), Image.NEAREST))
    out = Image.new("RGB", (win * zoom * 2 + 16, win * zoom), "white")
    out.paste(tiles[0], (0, 0))
    out.paste(tiles[1], (win * zoom + 16, 0))
    out.save(FIG / out_name)
    return FIG / out_name, round(player["h"]), round(max(ball["w"], ball["h"]))


def examples(split, gt_rows, names, out_name="examples.png"):
    tiles = []
    for nm in names:
        im = Image.open(img_path(split, nm)).convert("RGB")
        d = ImageDraw.Draw(im)
        lw = max(2, round(im.width / 400))
        for r in gt_rows:
            if r["image"] == nm:
                draw_box(d, r, (0, 210, 255) if r["group"] == "person" else (255, 230, 0), lw)
        tiles.append(im)
    h = 540
    tiles = [t.resize((round(t.width * h / t.height), h), Image.LANCZOS) for t in tiles]
    W = sum(t.width for t in tiles) + 16 * (len(tiles) - 1)
    canvas = Image.new("RGB", (W, h), "white")
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width + 16
    out = FIG / out_name
    canvas.save(out, quality=92)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid")
    ap.add_argument("--examples", nargs="*", default=None,
                    help="image filenames for examples.png (default: auto)")
    ap.add_argument("--overlays", nargs="*", default=[],
                    help="image filenames to draw full-frame overlays for")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    summary = json.loads((TAX / f"{args.split}_summary.json").read_text())
    sizes = list(summary["by_imgsz"].keys())
    base, new = sizes[0], sizes[-1]
    gt = {s: read_csv(TAX / f"{args.split}_gt_{s}.csv") for s in sizes}
    fp = {s: read_csv(TAX / f"{args.split}_fp_{s}.csv") for s in sizes}

    print(fig_taxonomy(summary, args.split, base, new))
    print(fig_recall_vs_size(gt, args.split, base, new))

    # examples: images with most labels, spread across the split
    if args.examples is None:
        per_img = defaultdict(lambda: [0, 0])
        for r in gt[base]:
            per_img[r["image"]][0 if r["group"] == "person" else 1] += 1
        with_ball = sorted([i for i, (p, b) in per_img.items() if b > 0])
        step = max(1, len(with_ball) // 3)
        args.examples = with_ball[::step][:3]
    print(examples(args.split, gt[base], args.examples))
    print(scale_inset(args.split, gt[base], args.examples[0]))

    for nm in args.overlays:
        stem = Path(nm).stem.split("_jpg")[0]  # e.g. frame_133490
        print(overlay(args.split, nm, gt[base], fp[base], f"overlay_{stem}_{base}.jpg"))
        print(overlay(args.split, nm, gt[new], fp[new], f"overlay_{stem}_{new}.jpg"))

    # one close-up per (group, category): the largest instance, plus 2 more
    misses = [r for r in gt[base] if not r["matched"]]
    for group in ("person", "ball"):
        for cat in summary["miss_priority"][group]:
            sel = [r for r in misses if r["group"] == group and r["category"] == cat]
            sel.sort(key=lambda r: -(r["w"] * r["h"]))
            for k, r in enumerate(sel[:3]):
                others = [dict(o, _color=BOX_HIT if o["matched"] else BOX_MISS)
                          for o in gt[base] if o["image"] == r["image"] and o is not r]
                c = crop_around(args.split, r, others,
                                preds=predictions(args.split, r["image"], base))
                c.save(FIG / f"crop_{group}_{cat}_{k}.jpg", quality=92)

    # background false positives at the baseline size: what are they?
    bg = [r for r in fp[base] if r["category"] == "background" and r["group"] == "person"]
    bg.sort(key=lambda r: (r["image"], r["x1"]))
    for k, r in enumerate(bg[::max(1, len(bg) // 12)][:12]):
        r = dict(r, w=r["x2"] - r["x1"], h=r["y2"] - r["y1"])
        crop_around(args.split, r, color=BOX_FP).save(FIG / f"fp_bg_{k}.jpg", quality=92)

    # fixed by the larger input: 640 miss, 1280 hit — side by side
    key = lambda r: (r["image"], r["group"], int(r["gt_id"]))
    new_by = {key(r): r for r in gt[new]}
    fixed = [r for r in gt[base] if not r["matched"] and new_by[key(r)]["matched"]]
    introduced = [new_by[key(r)] for r in gt[base]
                  if r["matched"] and not new_by[key(r)]["matched"]]
    fixed.sort(key=lambda r: (r["group"] != "ball", -(r["w"] * r["h"])))
    for k, r in enumerate(fixed[:4]):
        a = crop_around(args.split, r, color=BOX_MISS,
                        preds=predictions(args.split, r["image"], base))
        b = crop_around(args.split, r, color=BOX_HIT,
                        preds=predictions(args.split, r["image"], new))
        pair = Image.new("RGB", (a.width * 2 + 12, a.height), "white")
        pair.paste(a, (0, 0))
        pair.paste(b, (a.width + 12, 0))
        pair.save(FIG / f"fixed_{k}.jpg", quality=92)
    for k, r in enumerate(sorted(introduced, key=lambda r: -(r["w"] * r["h"]))[:3]):
        crop_around(args.split, r, preds=predictions(args.split, r["image"], new)
                    ).save(FIG / f"introduced_{k}.jpg", quality=92)
    print(f"crops written to {FIG.relative_to(REPO)}/  "
          f"(fixed {len(fixed)}, introduced {len(introduced)})")


if __name__ == "__main__":
    main()
