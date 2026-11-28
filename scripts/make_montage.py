"""Build labeled montage grids from a reproducible sample of dumped errors.

Reads results/errors_<split>_<imgsz>/errors.csv, draws a random sample of N
errors (fixed seed), and tiles their crops into grid images with a caption per
cell (sample #, type, group, box height in px). This lets a reviewer look at many
errors at once and assign a category to each by its sample number.

Also writes sample.csv: one row per sampled error, in montage order, with a blank
`category` column and the montage/cell it appears in.

Usage:
    python3 scripts/make_montage.py --errors results/errors_valid_640 --sample 150 --seed 117
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", type=Path, required=True,
                    help="dir containing errors.csv and crops/ (from dump_errors.py)")
    ap.add_argument("--sample", type=int, default=150)
    ap.add_argument("--seed", type=int, default=117)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cell", type=int, default=256, help="cell image size in px")
    args = ap.parse_args()

    errors_dir = args.errors.resolve()
    with open(errors_dir / "errors.csv") as f:
        rows = list(csv.DictReader(f))

    rng = random.Random(args.seed)
    if args.sample < len(rows):
        rows = rng.sample(rows, args.sample)
    # stable, readable order: group balls/misses together-ish by type then group
    rows.sort(key=lambda r: (r["type"], r["group"], r["image"], r["error_id"]))

    out_dir = errors_dir / "montage"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_page = args.cols * args.rows
    cap_h = 24
    cell_w = args.cell
    cell_h = args.cell + cap_h

    sample_rows = []
    page = None
    for i, r in enumerate(rows):
        sample_no = i + 1
        page_idx = i // per_page
        slot = i % per_page
        col, row = slot % args.cols, slot // args.cols
        if slot == 0:
            page = Image.new("RGB",
                             (cell_w * args.cols, cell_h * args.rows),
                             (28, 28, 28))
        crop = Image.open(errors_dir / r["crop_file"]).convert("RGB")
        # fit crop into cell, preserving aspect, centered on black
        cw, ch = crop.size
        scale = min(cell_w / cw, args.cell / ch)
        nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
        crop = crop.resize((nw, nh))
        cell = Image.new("RGB", (cell_w, args.cell), (0, 0, 0))
        cell.paste(crop, ((cell_w - nw) // 2, (args.cell - nh) // 2))
        x0, y0 = col * cell_w, row * cell_h
        page.paste(cell, (x0, y0 + cap_h))
        draw = ImageDraw.Draw(page)
        try:
            hpx = round(float(r["height_px"]))
        except ValueError:
            hpx = "?"
        tag = "M" if r["type"] == "miss" else "FP"
        caption = f"#{sample_no} {tag} {r['group']} h{hpx}"
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cap_h], fill=(50, 50, 50))
        draw.text((x0 + 4, y0 + 6), caption, fill=(255, 255, 0))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(90, 90, 90))

        sample_rows.append({
            "sample_no": sample_no,
            "error_id": r["error_id"],
            "image": r["image"],
            "type": r["type"],
            "group": r["group"],
            "height_px": r["height_px"],
            "width_px": r["width_px"],
            "crop_file": r["crop_file"],
            "montage_page": page_idx + 1,
            "category": "",
        })

        # flush page when full or at the end
        if slot == per_page - 1 or i == len(rows) - 1:
            page.save(out_dir / f"page_{page_idx + 1:02d}.jpg", quality=92)

    with open(errors_dir / "sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
        w.writeheader()
        w.writerows(sample_rows)

    n_pages = (len(rows) + per_page - 1) // per_page
    print(f"Sampled {len(rows)} errors (seed={args.seed}).")
    print(f"  montage pages -> {out_dir} ({n_pages} pages, {per_page}/page)")
    print(f"  sample manifest -> {errors_dir / 'sample.csv'}")


if __name__ == "__main__":
    main()
