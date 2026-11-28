# Error Taxonomy — YOLO11n on soccer (dev/valid split, imgsz 640)

_Draft produced 2026-11-27. These category labels were assigned by reviewing crop
images one by one. Treat them as a **first pass to verify**, not final truth — see
"How this was produced" and "To do" below._

## What this is

Our project (Archetype 5) asks: *what mistakes does YOLO11n make, and how common is
each type?* This file is the answer to the "how common" part — the source for
**Table 1**.

- Baseline run: `yolo11n.pt`, imgsz 640, conf 0.25, valid split (149 images).
- Total errors found: **771** (268 person misses, 404 person false positives,
  96 ball misses, 3 ball false positives) — matches `baseline_valid_ojdzs.json`.
- We categorized a **random sample of 150** of those 771 errors.

## Sampling procedure (defined, reproducible)

1. `src/dump_errors.py` saves every one of the 771 errors as a cropped image
   (`results/errors_valid_640/crops/`) + a row in `errors.csv`.
2. `scripts/make_montage.py --sample 150 --seed 117` draws a fixed random sample
   (seed 117) and tiles the crops into montage pages for review.
3. Each sampled error was assigned exactly one category (see priority rule).
4. `scripts/apply_labels.py` writes the labels to `labeled_sample.csv` and the
   tally to `taxonomy_counts.csv`.

Re-running with the same seed gives the same 150 errors, so the sample is
reproducible.

## Category definitions + priority rule

Each error gets **one** category. When more than one could apply, take the first
that matches, in this order (this is what keeps the categories non-overlapping —
the fix the proposal feedback asked for):

**Misses** (a labelled object the detector did not find):
1. `edge_cutoff` — object clipped by the frame border. _(0 in this sample.)_
2. `tiny_ball` — ball, fully visible in the open, missed purely due to small size.
3. `ball_occluded` — ball touching/behind a player's foot or body, or blurred.
4. `occluded_player` — person overlapping/blocked by other players (incl. goalmouth
   scrambles and congested play). Occlusion beats size.
5. `distant_player` — isolated person, height < ~40 px, missed due to being small/far.
6. `other_miss` — visible, normal-size person, no occlusion/edge/size reason
   (usually motion blur or unusual appearance).

**False positives** (a detection with no matching label):
7. `fp_unlabeled_person` — a **real person** the dataset simply didn't label:
   sideline staff, substitutes, coaches, photographers, ball boys, assistant refs.
8. `fp_duplicate_player` — an extra or offset box on/beside a real on-pitch player
   (double detection, or a box too offset to match at the IoU threshold).
9. `fp_crowd_background` — on crowd/stands/advertising texture. _(0 clear cases;
   folded into fp_other here.)_
10. `fp_other` — phantom on field markings, corner flags, motion-blur smears, or
    an unclear white blob.

## Draft Table 1 — error categories (sample of 150)

| Category | Count | Percent | Person | Ball |
|----------|------:|--------:|-------:|-----:|
| fp_unlabeled_person | 56 | 37.3% | 56 | 0 |
| occluded_player     | 41 | 27.3% | 41 | 0 |
| tiny_ball           | 20 | 13.3% | 0  | 20 |
| fp_duplicate_player | 15 | 10.0% | 15 | 0 |
| other_miss          | 9  | 6.0%  | 9  | 0 |
| fp_other            | 5  | 3.3%  | 4  | 1 |
| ball_occluded       | 3  | 2.0%  | 0  | 3 |
| distant_player      | 1  | 0.7%  | 1  | 0 |
| **TOTAL**           | **150** | **100%** | **126** | **24** |

(Full per-error data: `results/errors_valid_640/labeled_sample.csv`.
Tally: `results/errors_valid_640/taxonomy_counts.csv`.)

## Key findings (for the presentation)

1. **~37% of all errors are not real model mistakes — they're dataset labeling
   gaps.** The detector correctly finds sideline staff, subs, and photographers who
   the dataset never labeled, so they're scored as false positives. This is the
   single biggest "error" category and it says more about the labels than the model.
   We should report false positives *with and without* this category.

2. **Among genuine misses, occlusion is the #1 cause** (`occluded_player`, 27% of
   all errors / the large majority of person misses). Players are missed when they
   overlap other players, especially in goalmouth scrambles.

3. **The ball is missed because it is tiny** (`tiny_ball` dominates ball misses).
   This matches the 20% ball recall in the baseline.

4. **Implication for the resolution experiment (Step 4 / Table 2):** higher input
   resolution (1280) most plausibly helps the *size-caused* categories — `tiny_ball`
   and `distant_player` — and less so `occluded_player` (occlusion isn't a pixel
   problem). So the 1280 run is the real test of whether "too small" explains the
   ball misses. Pick the target category deliberately: the largest *true-miss*
   category is `occluded_player`, but the category our hypothesis predicts a fix for
   is `tiny_ball`. Report both.

## How this was produced (be transparent about this)

These labels were assigned by an AI assistant (Claude) reviewing each crop, using
the definitions above. That makes them a **fast first pass**, not a verified ground
truth. Two things we still owe:

## To do (Step 3 — verification, human)

- [ ] At least two team members independently re-label the same ~30 of these crops
      and compare against each other (and against this draft) to confirm the
      definitions are applied consistently (the proposal's inter-annotator check).
      Use `labeled_sample.csv` rows; blank out the `category` column for a clean
      re-label, then measure agreement.
- [ ] Spot-check the borderline calls, especially `tiny_ball` vs `ball_occluded`
      (ball at feet) and `fp_unlabeled_person` vs `fp_duplicate_player` (on-pitch
      player vs sideline person).
- [ ] Decide whether to grow the sample beyond 150 for the final numbers.
