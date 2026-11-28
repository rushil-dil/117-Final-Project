"""Build review montages: each sampled crop captioned with its ASSIGNED category.

Reads results/errors_<split>_<imgsz>/labeled_sample.csv and tiles the crops with
"#<sample_no>  <category>" on each cell, so a human can scan the pages and flag any
label they disagree with (by sample number).

Usage:
    python3 scripts/make_labeled_montage.py --errors results/errors_valid_640
Outputs labeled montage pages to <errors>/review/page_*.jpg
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

# muted color per category family, just to make the pages scannable
FP = (255, 170, 60)      # orange-ish caption for false positives
MISS = (120, 220, 255)   # blue-ish caption for misses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", type=Path, required=True)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cell", type=int, default=256)
    args = ap.parse_args()

    errors_dir = args.errors.resolve()
    with open(errors_dir / "labeled_sample.csv") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["sample_no"]))

    out_dir = errors_dir / "review"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_page = args.cols * args.rows
    cap_h = 26
    cell_w = args.cell
    cell_h = args.cell + cap_h
    page = None

    for i, r in enumerate(rows):
        slot = i % per_page
        col, row = slot % args.cols, slot // args.cols
        page_idx = i // per_page
        if slot == 0:
            page = Image.new("RGB", (cell_w * args.cols, cell_h * args.rows), (24, 24, 24))
        crop = Image.open(errors_dir / r["crop_file"]).convert("RGB")
        cw, ch = crop.size
        scale = min(cell_w / cw, args.cell / ch)
        nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
        crop = crop.resize((nw, nh))
        cell = Image.new("RGB", (cell_w, args.cell), (0, 0, 0))
        cell.paste(crop, ((cell_w - nw) // 2, (args.cell - nh) // 2))
        x0, y0 = col * cell_w, row * cell_h
        page.paste(cell, (x0, y0 + cap_h))
        draw = ImageDraw.Draw(page)
        color = FP if r["type"] == "false_positive" else MISS
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cap_h], fill=(45, 45, 45))
        draw.text((x0 + 4, y0 + 2), f"#{r['sample_no']}  {r['category']}",
                  fill=color)
        draw.text((x0 + 4, y0 + 14), f"{r['type'][:4]} {r['group']} h{float(r['height_px']):.0f}",
                  fill=(150, 150, 150))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(80, 80, 80))

        if slot == per_page - 1 or i == len(rows) - 1:
            page.save(out_dir / f"page_{page_idx + 1:02d}.jpg", quality=92)

    n_pages = (len(rows) + per_page - 1) // per_page
    print(f"Wrote {n_pages} review pages -> {out_dir}")
    print("Blue caption = a MISS, orange = a FALSE POSITIVE. Flag any # you disagree with.")


if __name__ == "__main__":
    main()
