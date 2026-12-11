# Results summary — CS117 Team 7 (pipeline B, supplementary)

> **Note (added after grading):** this file summarizes *pipeline B*, a parallel
> analysis. The final slides were built from *pipeline A* (`src/analyze_errors.py`,
> `src/make_figures.py`). See the Results table in `README.md` for every slide
> number and its source. Both pipelines give the same recall and fixed/introduced
> counts. They differ in the taxonomy (manual sample of 150 here, rule-based on all
> misses on the slides) and in the leakage check.

_One-page summary of every measured result. Detail lives in `TAXONOMY.md`,
`RESOLUTION.md`, `LEAKAGE.md`; raw numbers in `results/`. All measured with
`yolo11n.pt` (COCO-pretrained, no fine-tuning), conf 0.25, IoU match ≥ 0.5 person /
≥ 0.3 ball._

## The question and the answer

**Q:** What does YOLO11n get wrong on soccer footage, how often, and does higher
input resolution fix the most size-related failure?

**A in one line:** It detects **people well (~86–89%)** but the **ball badly
(~18–20%)**; the ball is missed because it is **tiny**, and raising resolution to
1280 **helps the ball a little (+5–8 pts)** but not people — and it **doubles the
false positives**.

## Headline numbers — baseline (imgsz 640)

| Class | Dev recall | Test recall |
|-------|-----------:|------------:|
| Person | 85.7% | 89.1% |
| Ball | 20.0% | 18.3% |

Source: `results/resolution_compare_{valid,test}.json` (the `recall_low` fields),
and `results/baseline_valid_ojdzs.json`.

## Table 1 — error taxonomy (150 errors sampled from 771, dev split)

| Category | n | % | meaning |
|----------|--:|--:|---------|
| fp_unlabeled_person | 56 | 37% | model found a **real person the dataset didn't label** (bench/staff) |
| occluded_player | 41 | 27% | player missed, blocked by other players |
| tiny_ball | 20 | 13% | ball missed, small & in the open |
| fp_duplicate_player | 15 | 10% | extra box on an already-detected player |
| other_miss | 9 | 6% | player visible but missed |
| fp_other | 5 | 3% | hallucinated person/ball (flag, blob) |
| ball_occluded | 3 | 2% | ball missed at a player's feet |
| distant_player | 1 | 1% | player too small/far |

Detail + category definitions + priority rule: `TAXONOMY.md`. Per-error labels:
`results/errors_valid_640/labeled_sample.csv`.

## Table 2 — does resolution help? (imgsz 640 → 1280)

| | Person (dev) | Ball (dev) | Person (test) | Ball (test) |
|---|---:|---:|---:|---:|
| Recall 640 | 85.7% | 20.0% | 89.1% | 18.3% |
| Recall 1280 | 85.8% | **28.3%** | 88.5% | **23.5%** |
| Misses fixed @1280 | 96 | 24 | 79 | 17 |
| Misses introduced @1280 | 93 | 14 | 89 | 11 |
| False positives 640 → 1280 | 404 → 825 | 3 → 21 | 189 → 458 | 6 → 16 |

Detail: `RESOLUTION.md`. Raw: `results/resolution_compare_*.json`.

## The plot — recall vs object size

`results/recall_by_size_valid.png` (and `_test.png`). Person recall rises
monotonically with object height (≈69% at 30–45px → ≈94% at 90+px); the ball lives
entirely in the smallest bin (<20px), which is why its recall is low. This is the
visual that explains *why* the ball fails. Data: `results/recall_by_size_*.csv`.

## Four findings for the slides

1. **The ball is the real failure.** ~80% of balls are missed, because almost every
   ball is <20px. Person detection is already good.
2. **Resolution helps the ball a little, not people.** 1280 lifts ball recall +5–8
   pts (consistent with "too few pixels" being a cause), but the change is **not
   statistically significant** (exact McNemar p = 0.14 dev / 0.34 test;
   `results/significance_{valid,test}.json`). It does ~nothing for people, whose
   main failure is **occlusion**, not a pixel problem.
3. **Resolution is not free.** False positives roughly double (person) / 3–7× (ball)
   at 1280.
4. **The false-positive count is misleading.** ~37% of "false positives" are the
   model correctly finding **real people the dataset never labeled** (bench, staff).
   The true false-positive rate is far lower than the raw 404.

## Caveats to disclose

- **Single match.** The whole dataset is one game (Man City v Man United, Community
  Shield), split randomly by frame — not by clip. ~10% of test images have a
  near-duplicate in dev, so held-out test numbers are slightly optimistic but match
  dev closely. Detail: `LEAKAGE.md`.
- **Taxonomy labels** were an AI-assisted first pass; the inter-annotator double-check
  (two members re-label ~30) is the remaining human verification (`TAXONOMY.md`).
- **"Most important" (ball, low recall) ≠ "most common error by count"** (unlabeled
  people / occluded players). We focus the resolution test on the ball because it is
  the class the model actually fails at.

## How to regenerate anything

```bash
python3 src/evaluate_baseline.py --split valid          # baseline recall
python3 src/dump_errors.py --split valid                # error crops + errors.csv
python3 scripts/make_montage.py --errors results/errors_valid_640 --sample 150 --seed 117
python3 scripts/apply_labels.py                         # Table 1 tally
python3 src/compare_resolution.py --split valid         # Table 2 (use --split test too)
python3 src/recall_by_size.py --split valid             # the plot
python3 src/significance.py --split valid               # McNemar test (use --split test too)
python3 scripts/check_leakage.py                        # leakage check
```

Crop/montage/review images are git-ignored (regenerable); everything numeric and the
plot PNGs are committed.
