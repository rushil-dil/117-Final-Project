# Resolution comparison (imgsz 640 vs 1280) — Table 2

_Measured 2026-11-27 on the valid/dev split (149 images), `yolo11n.pt`, conf 0.25.
Source numbers: `results/resolution_compare_valid.json`. Reproduce with
`python3 src/compare_resolution.py --split valid --out results/resolution_compare_valid.json`._

This is the "own-method" result that answers the second half of our research
question: **does raising the input resolution reduce the misses?**

## How it's measured

For every ground-truth box we record whether the detector matched it at 640 **and**
at 1280 (same greedy IoU matching as the baseline: IoU ≥ 0.5 person / ≥ 0.3 ball).
Comparing the two per box lets us separate:

- **fixed** — missed at 640, found at 1280 (the hoped-for effect)
- **introduced** — found at 640, missed at 1280 (errors the bump *breaks*)
- false positives at each resolution (the precision-side cost)

Reporting *fixed and introduced separately* (not just the net), and reporting the
false-positive change, are the two proposal-feedback fixes.

## Table 2

| Metric | Person | Ball |
|--------|-------:|-----:|
| Ground-truth boxes | 1867 | 120 |
| Recall @640 | 85.7% | 20.0% |
| Recall @1280 | 85.8% | **28.3%** |
| Misses @640 | 268 | 96 |
| Misses fixed @1280 | 96 (35.8% of @640 misses) | 24 (25.0%) |
| **Misses introduced @1280** | **93** | 14 |
| Net miss change | −3 | **−10** |
| False positives @640 | 404 | 3 |
| False positives @1280 | **825** | **21** |

## What we conclude (stated carefully)

Our proposal said: *if higher resolution fixes most errors in the largest group,
those errors come from objects being too small; if it helps little, the cause is
something else (occlusion, blur, appearance).* The result splits cleanly by class:

1. **Ball — resolution helps, partially.** Recall rises 20.0% → 28.3% (+8.3 pts;
   net 10 more balls found). This supports the hypothesis that the `tiny_ball`
   misses come from **too few pixels** — give the model more pixels and it finds a
   quarter of the balls it was missing. But it is *partial*: 72 of 96 ball misses
   remain, so small size is not the whole story (motion blur / ball-at-feet persist).

2. **People — resolution does essentially nothing.** Recall moves 85.7% → 85.8%.
   96 misses are fixed but 93 new ones appear — nearly a wash. This matches the
   taxonomy: the dominant person failure is **occlusion** (`occluded_player`), and
   occlusion is not a resolution problem. More pixels can't un-hide a blocked player.

3. **Resolution is not a free win — precision gets worse.** False positives roughly
   **double for people (404 → 825)** and go up **~7× for the ball (3 → 21)**. At
   1280 the model fires far more phantom/duplicate detections. So "just raise the
   resolution" trades a modest ball-recall gain for a large increase in false
   alarms.

**Bottom line:** raising resolution is a useful *first* fix for the size-limited
ball, but not for the occlusion-limited players, and it carries a real
false-positive cost. Fine-tuning or tracking (not resolution) would be the next
thing to try for the occlusion-dominated person misses — consistent with our
proposal's "the other way" branch.

## Held-out test split — the same story holds

Re-run once on the untouched **test** split (148 images,
`results/resolution_compare_test.json`). The numbers and the conclusion match the
dev split:

| Metric | Person | Ball |
|--------|-------:|-----:|
| Ground-truth boxes | 1947 | 115 |
| Recall @640 | 89.1% | 18.3% |
| Recall @1280 | 88.5% | **23.5%** |
| Misses fixed @1280 | 79 (37.1%) | 17 (18.1%) |
| Misses introduced @1280 | 89 | 11 |
| False positives @640 → @1280 | 189 → 458 | 6 → 16 |

Same three findings as dev: the ball improves with resolution (+5.2 pts), the
person does not (−0.6 pt), and false positives roughly double/triple at 1280. The
result is not an artifact of the dev split. (Reminder from `LEAKAGE.md`: ~10% of
test images have a near-duplicate in dev, so these test figures are slightly
optimistic but not materially different from dev.)

## Caveats

- "Fixed / introduced" is computed per ground-truth box via IoU matching, so a box
  that is found at both resolutions but with a slightly different detection still
  counts as a hit at both — we track *whether* each object was found, not detection
  quality.
- The false-positive counts include the `fp_unlabeled_person` effect from the
  taxonomy (real but unlabeled sideline people); at 1280 the model simply finds more
  of them, which inflates the raw FP numbers.
