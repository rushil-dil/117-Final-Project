# Split-leakage check (train / valid / test)

_Run 2026-11-27. Script: `scripts/check_leakage.py`. Raw numbers:
`results/leakage_report.json`._

Our proposal said we would **split the data by match clip** because neighbouring
broadcast frames are near-duplicates, and that near-duplicates across splits would
inflate our dev/test scores. This check tests whether the dataset we actually use
(`football-players-ball-ojdzs`) is split that way. It is not.

## What we found

**1. The dataset is one single match.** Every image is a frame from one broadcast:
the on-screen scoreboard reads *Man City 0–0 Man United, FA Community Shield*. The
`frame_<N>` index is the source-video frame number, and the three splits' ranges
fully overlap:

| Split | n | frame range | median step |
|-------|---|-------------|-------------|
| train | 1190 | 140 – 149 660 | 70 |
| valid | 149 | 1 330 – 147 280 | 70 |
| test  | 148 | 2 450 – 91 700 | 280 |

Interleaved ranges = a **random frame split**, not a split by clip/time. (There is
only one match here, so a true split "by clip" across different games is not even
possible with this dataset.)

**2. Near-duplicate frames cross the splits.** Using an 8×8 dHash (Hamming ≤ 6),
there are 194 cross-split near-duplicate pairs. Example confirmed by eye:
`train/frame_63560` (clock 42:16) and `test/frame_63700` (clock 42:22) are the same
kickoff formation **6 seconds apart** — one in train, its near-twin in "held-out"
test.

## Why this is *mostly* not a problem for us — and where it is

**We never train on this data.** Our method runs the COCO-pretrained `yolo11n.pt`
with **no fine-tuning**, so the `train` split is effectively unused, and
train↔test / train↔valid leakage cannot inflate our numbers (nothing is fit to the
train frames).

**The one leak that matters is dev(valid) ↔ test**, because we tune our error
categories and thresholds on valid and then evaluate once on test. There:

- **16 valid↔test near-duplicate pairs** (dHash ≤ 6),
- affecting **15 of 148 test images (~10%)** and 13 of 149 valid images (~9%).

So about a tenth of the "held-out" test has a near-twin in the dev set. Modest, but
it means the final test numbers are slightly optimistic and not perfectly held out.

## Caveat on the method

8×8 dHash captures **global framing**, so it also flags frames with the same wide
camera angle but different player positions (e.g. two wide shots ~36 000 frames
apart still hash close). The 16 valid↔test pairs are therefore an **upper bound** on
genuinely near-identical frames; some are "same framing, different moment." Either
way, tightening the dev/test separation is cheap and removes the ambiguity.

## Recommendation (before the one-shot test eval — Step 6b)

Because this is a single match and we don't train, use a **temporal dev/test split
with a buffer** instead of the shipped random one:

1. Combine the valid + test frames and sort by `frame_<N>`.
2. Assign an **early** contiguous block to dev and a **late** contiguous block to
   test, dropping a buffer of frames around the boundary so no near-duplicate
   straddles it.
3. Freeze categories/thresholds on dev, then evaluate test **once**.

Quicker alternative if we keep the shipped splits: **drop the 15 leaking test images
(and their valid twins)** before the final test evaluation, and report test on the
clean remainder. Either option is defensible; both should be disclosed in the
presentation.

Whichever we choose, this should happen as part of Step 6b (the held-out test run),
after the taxonomy categories are frozen via the inter-annotator check.
