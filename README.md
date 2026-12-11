# CS117 Final Project — Team 7: What does YOLO11n miss on the soccer pitch?

Members: Aditya Jain, Michelle Makhija, Rushil Dileep, Varun Mehul Nanavati

## Summary

We ask which errors a pretrained YOLO11n detector makes on people and the ball in
soccer footage, how often each happens, and whether a 1280 px input (instead of
640) reduces the most common one. We match detections to labels, put every miss into
exactly one category with a fixed priority rule, and compare input sizes object by
object. At 640 px YOLO11n finds 85.7% of people but only 20.0% of balls on 149 dev
images. The top misses are a ball at a player's feet (76 of 96 ball misses) and a
misplaced person box (105 of 268). At 1280 px, ball recall rises 8.3 points on dev
(95% bootstrap CI −1.7 to +18.5) and 5.2 on held-out test (−3.6 to +13.9). Person
recall doesn't change, and false positives roughly double.

## Code map

All files below are ours; some were written with Claude Code (see "AI tools" in the
next section). There are two analysis pipelines. **The slides come from pipeline A.**
Pipeline B is an earlier, parallel analysis whose results are in `RESULTS.md` and
are listed under "Supplementary results".

| Path | What it does |
|------|--------------|
| `src/evaluate_baseline.py` | Runs YOLO11n on a split, merges player/referee into `person`, greedy IoU matching (0.5 person / 0.3 ball), writes recall, miss and false-positive counts. The other `src/` scripts import its matching code and data path. |
| **Pipeline A (presentation)** | |
| `src/analyze_errors.py` | Runs YOLO11n at several input sizes (640, 960, 1280), assigns each miss and false positive one rule-based category (priority order, thresholds frozen on dev), and compares sizes object by object: fixed, introduced, and an image-level bootstrap 95% CI for the recall change. Writes `results/taxonomy/`. |
| `src/make_figures.py` | Builds every slide figure from `results/taxonomy/`: the taxonomy bar chart, example frames, the pixel-scale inset, full-frame overlays, per-category miss close-ups, background-FP crops, and fixed/introduced pairs. Writes `results/figures/`. |
| `scripts/check_split_leakage.py` | Near-duplicate check between splits (16×16 dHash, ≤ 10 of 256 bits, plus shared source names). Needs the full download, since it compares against `train`. |
| **Pipeline B (supplementary)** | |
| `src/dump_errors.py` | Saves every 640 px error as an image crop plus a row in `errors.csv`. |
| `scripts/make_montage.py` | Draws a seeded random sample of 150 errors (seed 117) and tiles the crops into review pages. |
| `scripts/apply_labels.py` | Holds the manual category label for each sampled error and writes the tally (`RESULTS.md` Table 1). |
| `scripts/make_labeled_montage.py` | Renders sampled crops captioned with their assigned category, for review. |
| `src/compare_resolution.py` | Per-box 640 vs 1280 comparison (fixed, introduced, missed at both, FPs). Its numbers match pipeline A's. |
| `src/recall_by_size.py` | Recall per pixel-height bin and resolution; plot plus per-box CSV. |
| `src/significance.py` | Exact McNemar test of the 640 → 1280 change from the per-box CSV (added after grading; complements the bootstrap CI on slide 7). |
| `scripts/check_leakage.py` | Frame-index adjacency and 8×8 dHash near-duplicate check (`LEAKAGE.md`). |
| **Other** | |
| `scripts/download_data.py` | Downloads the full dataset from Roboflow (optional; needs a free API key). |
| `data/sample/` | Committed copy of the dataset's `valid` (149) and `test` (148) splits, 16 MB, CC BY 4.0. Every reported experiment runs on it. |
| `results/` | Saved outputs behind every reported result (see the Results table). |
| `RESULTS.md`, `TAXONOMY.md`, `RESOLUTION.md`, `LEAKAGE.md` | Write-ups of the pipeline B results. |

## Borrowed code, models, and data

| What | Link | How we used it |
|------|------|----------------|
| YOLO11n pretrained weights (`yolo11n.pt`, COCO) | <https://docs.ultralytics.com/models/yolo11/> | The detector we study, used unchanged with no fine-tuning. Ultralytics downloads the weights (about 5 MB) on first run. We use COCO class 0 (`person`) and 32 (`sports ball`). |
| Ultralytics library | <https://github.com/ultralytics/ultralytics> | Model loading and inference. Installed from pip, not modified. |
| Dataset "Football Players & Ball" v2 (`new-workspace-4dtyu/football-players-ball-ojdzs-s4i2s`), Roboflow Universe, CC BY 4.0 | <https://universe.roboflow.com/new-workspace-4dtyu/football-players-ball-ojdzs-s4i2s/dataset/2> | Images and boxes for every experiment. The `valid` and `test` splits are redistributed unchanged in `data/sample/` under CC BY 4.0, with Roboflow's attribution files. `train` is not used, because we don't train. |
| Roboflow Python SDK | <https://github.com/roboflow/roboflow-python> | Used by `scripts/download_data.py` for the optional full download. Not modified. |
| Okabe-Ito colour-blind-safe palette | <https://jfly.uni-koeln.de/color/> | Line colours in `recall_by_size.py`. |
| Earlier dataset (dropped): `football-players-detection-3zvbc` | <https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc> | Only the proposal-era run that motivated switching datasets. No results from it are reported. |

This repository is not a fork, and no third-party code is copied into it, so there
is no `third_party/`.

**AI tools.** We used Claude (Anthropic) and **Claude Code**,
<https://claude.com/claude-code>. The team chose the question, method, settings and
categories, and checked the outputs. One example we caught (reported at check-in):
on the first dataset, ball recall came back 0% and Claude said it was a pipeline bug
in the `ball` → `sports ball` mapping. We checked the mapping ourselves and it was
correct. The highest `sports ball` confidence on any image was 0.123, below our 0.25
threshold, so the ball was simply too small. That is why we switched datasets.

| File or task | How Claude / Claude Code was used |
|------|-------------|
| `src/evaluate_baseline.py` | Written by Aditya. Claude was used to fix and debug it (check-in item 6). |
| `scripts/download_data.py` | Assisted: helped automate the Roboflow download and class mapping. |
| `src/analyze_errors.py`, `src/make_figures.py`, `scripts/check_split_leakage.py` | Written with Claude Code, which helped write and debug them. |
| `src/dump_errors.py`, `src/compare_resolution.py` | Substantially written by Claude Code. |
| `src/significance.py` | Substantially written by Claude Code (added after grading). |
| Slide 9 "rules vs blind spot check" (14 of 22) and "21 of 22 FPs are real people" | The blind visual spot check of 24 misses and 24 false positives was done by Claude Code reviewing crops. |
| Error-category labels in `scripts/apply_labels.py` (pipeline B) | Claude assigned the 150 labels by reviewing each crop against the definitions in `TAXONOMY.md`. The planned human re-labeling check was not done, so treat that table as an AI-assisted first pass. |
| `README.md`, `RESULTS.md`, `TAXONOMY.md`, `RESOLUTION.md`, `LEAKAGE.md`, slide text | Drafted with Claude Code, then edited by the team. |

Written by the team without substantial AI code: `src/recall_by_size.py`,
`scripts/make_montage.py`, `scripts/make_labeled_montage.py`,
`scripts/check_leakage.py`, and the code (not the labels) of `scripts/apply_labels.py`.

## Setup and experiments

Tested from a fresh clone with Python 3.12 on macOS, CPU only.

```bash
git clone https://github.com/rushil-dil/117-Final-Project.git
cd 117-Final-Project
python3 -m pip install -r requirements.txt
```

**Data.** No download is needed. The dataset's `valid` (149 images) and `test` (148)
splits are committed in `data/sample/` (16 MB, CC BY 4.0), and every script uses
them by default. `yolo11n.pt` downloads automatically on first use. Only the two
leakage checks need the `train` split. For those, get the full dataset from the
Roboflow page in a browser (YOLOv8 format) and unzip it into
`datasets/football-players-ball-ojdzs/`, or run
`ROBOFLOW_API_KEY=<free key> python3 scripts/download_data.py`. When that folder
exists, the scripts use it instead of `data/sample/`.

**Experiments.** Each command runs on its own and writes to `results/`. Times are
from the fresh-clone test on a laptop CPU; nothing takes more than about 10 minutes,
so no reduced version is needed.

```bash
# 1. Baseline, imgsz 640 (slide 3, check-in)                          ~20 s
python3 src/evaluate_baseline.py --split valid --out results/baseline_valid_ojdzs.json

# 2. Pipeline A: taxonomy + 640/960/1280 comparison + bootstrap CIs (slides 5-7, 9)
python3 src/analyze_errors.py --split valid --imgsz 640 960 1280      # ~1.5 min
python3 src/analyze_errors.py --split test  --imgsz 640 960 1280      # ~1.5 min, run once

# 3. Slide figures (slides 2, 3, 5, 6, 8, 9); reads step 2's output     ~10 s
python3 src/make_figures.py --split valid --overlays \
  frame_133490_jpg.rf.fc6fbac394dc3dbb635d82d405ab20dc.jpg \
  frame_132370_jpg.rf.3a39cd5eb3fa0f8d7a714310dd19a784.jpg

# 4. Leakage check (slide 4); needs the full download (see Data)
python3 scripts/check_split_leakage.py

# Supplementary (pipeline B)
python3 src/compare_resolution.py --split valid --out results/resolution_compare_valid.json
python3 src/compare_resolution.py --split test  --out results/resolution_compare_test.json
python3 src/recall_by_size.py --split valid          # and --split test
python3 src/significance.py --split valid            # and --split test; reads recall_by_size output
python3 src/dump_errors.py --split valid
python3 scripts/make_montage.py --errors results/errors_valid_640 --sample 150 --seed 117
python3 scripts/apply_labels.py
python3 scripts/check_leakage.py                     # needs the full download
```

Error crops and montage pages from pipeline B are git-ignored because they are
regenerable. Every numeric output and every slide figure is committed.

## Results

Slide numbers refer to `Team7_final_presentation.pptx` (9 slides). Every command
runs from a fresh clone against `data/sample/`. FP counts on slide 7 are person plus
ball; the summary JSON stores them separately.

| Slide: result | Value | Produced by | Saved output |
|---------------|-------|-------------|--------------|
| 2: pixel scale of a player vs the ball | player 74 px tall, ball 16 px | `python3 src/make_figures.py --split valid` | `results/figures/scale.png`, `examples.png` |
| 3: baseline recall, dev (also check-in 2b) | person 85.7% (1599/1867), ball 20.0% (24/120) | `python3 src/evaluate_baseline.py --split valid` | `results/baseline_valid_ojdzs.json` |
| 3: found / missed / FP overlay | dev frame at 640 px | `make_figures.py --split valid --overlays <frame>` (Setup, step 3) | `results/figures/overlay_frame_133490_640.jpg` |
| 4: split-leakage check | 0 near-duplicate frames between splits (16×16 dHash ≤ 10/256 bits), 0 shared source names | `python3 scripts/check_split_leakage.py` (needs the full download) | `results/split_leakage.json` |
| 5: priority rules and thresholds | occluded ≥ 30%, small < 50 px, tiny < 12 px, frozen on dev | `python3 src/analyze_errors.py --split valid --imgsz 640 960 1280` | `results/taxonomy/valid_summary.json` (`taxonomy_thresholds`, `miss_priority`); crops `results/figures/crop_*.jpg` |
| 6: top misses at 640 → 1280 | ball at feet 76 → 62 of 96 ball misses; misplaced person box 105 → 114 of 268 | same `analyze_errors.py` run | `results/taxonomy/valid_summary.json` (`by_imgsz.*.miss_categories`); `results/figures/taxonomy_valid.png` |
| 7: recall at 640 / 960 / 1280 | dev person 85.7 / 86.3 / 85.8%, ball 20.0 / 23.3 / 28.3%; test person 89.1 / 89.9 / 88.5%, ball 18.3 / 29.6 / 23.5% | `analyze_errors.py --split valid` and `--split test` (`--imgsz 640 960 1280`) | `results/taxonomy/{valid,test}_summary.json` (`by_imgsz`) |
| 7: false positives | dev 407 / 653 / 846; test 195 / 374 / 474 | same | same (`fp`, person + ball) |
| 7: fixed / new misses vs 640 | dev 1280: person 96/93, ball 24/14; test 1280: person 79/89, ball 17/11 (960 rows also in the file) | same | same (`comparisons`) |
| 7: ball gain with 95% bootstrap CI | dev +8.3 pts (−1.7 to +18.5); test +5.2 (−3.6 to +13.9) | same (2,000 image-level resamples, seed 0) | same (`comparisons."640->1280".ball.recall_change_ci95`) |
| 8: three objects missed at both 640 and 1280 | ball at a boot, diving keeper (34 px, "small"), legs-only box | `make_figures.py --split valid` | `results/figures/crop_*.jpg`; miss status in `results/taxonomy/valid_gt_{640,1280}.csv` |
| 9: camera-pan blur | 12 misses in one frame (`frame_133490`) | `analyze_errors.py --split valid` | `results/taxonomy/valid_gt_640.csv`; `results/figures/overlay_frame_133490_{640,1280}.jpg` |
| 9: rules vs blind spot check; FPs are real people | 14 of 22 misses agree; 21 of 22 sampled background FPs are unlabeled people | Visual spot check by Claude Code (see AI tools). **The per-crop record was not saved, so this row cannot be reproduced from the repo.** The measured part: 334 of the 404 person FPs at 640 overlap no label (`fp_categories.background`). | `results/taxonomy/valid_summary.json`; crops `results/figures/fp_bg_*.jpg` |
| Q&A: misses with an under-confident correct box | 188 of 268 person misses had a correct box at conf 0.01–0.25 | `analyze_errors.py --split valid` | `results/taxonomy/valid_summary.json` (`miss_sub_threshold`) |

**Supplementary results (pipeline B, not on the slides)**

| Result | Value | Produced by | Saved output |
|--------|-------|-------------|--------------|
| Exact McNemar test, 640 → 1280 | ball p = 0.143 dev / 0.345 test; person p = 0.884 / 0.488; none significant at 0.05, matching the slide 7 CIs | `python3 src/significance.py --split valid` (and `test`) | `results/significance_{valid,test}.json` |
| Manually labeled taxonomy, 150 sampled errors | fp_unlabeled_person 37%, occluded_player 27%, tiny_ball 13%, … | `dump_errors.py`, then `make_montage.py`, then `apply_labels.py` | `results/errors_valid_640/taxonomy_counts.csv` |
| Recall vs object height | person 68.7% at 30–45 px → 93.6% at 90+ px | `python3 src/recall_by_size.py --split valid` (and `test`) | `results/recall_by_size_{valid,test}.{png,csv}` |
| Leakage, 8×8 dHash and frame index | one match, random frame split; 16 valid↔test pairs at ≤ 6/64 bits, an upper bound that also flags same camera framing | `python3 scripts/check_leakage.py` (needs the full download) | `results/leakage_report.json`, `LEAKAGE.md` |

The two leakage checks differ because the 8×8 hash is coarser: it flags frames
with the same wide camera angle as duplicates. The finer 16×16 hash finds none.
Either way, we never train, so train frames cannot inflate our numbers.

**Caveats.** All frames come from one match, so results may not hold for other
games. Frames are stored at 640 px, so 1280 is an upscale with no new detail. The
slide 9 spot check is AI-assisted and its record was not saved.

## Design notes

- **Metric — per-class recall (plus miss/false-positive counts).** The project
  asks *what the detector misses and why*, so recall is the natural headline, and
  we also log false positives for the error taxonomy. (We do not report mAP: a
  failure taxonomy cares about which objects are missed, not a precision-recall
  ranking.)
- **Two merged classes (person, ball).** The datasets label players, referees and
  keepers separately, but the COCO model only has a single `person` class, so we
  merge all person-type labels into `person` and map the dataset `ball` to COCO
  `sports ball`. The mapping is keyword-based, so it is robust to different class
  names across dataset versions.
- **IoU thresholds 0.5 (person) / 0.3 (ball).** People are large and benefit from a
  strict overlap test; the ball is tiny, where a strict IoU would reject detections
  that are essentially correct, so we relax it to 0.3.
- **Greedy one-to-one matching, highest IoU first.** Each ground-truth box is
  matched to at most one detection, which answers "was this object found at all."
- **Baseline settings fixed at imgsz 640, conf 0.25.** These are the defaults from
  our proposal and the operating point we evaluate against.
- **Dev/test discipline.** We develop (define categories, check the matching
  script) on the `valid` split only. The `test` split is held out and evaluated
  once, after the categories and thresholds are frozen.

### Why we switched datasets

Our proposal used `roboflow-jvuqo/football-players-detection-3zvbc`, a set of
wide, zoomed-out broadcast frames. On that data the same pipeline scored
**56.9% person / 0.0% ball** at imgsz 640 — the ball's single highest `sports ball`
confidence on any dev image was 0.123, below the 0.25 threshold, so **no ball ever
passed**. We verified this was not a bug (the class mapping is correct; the model
simply never clears the threshold). The problem was **image scale**: players and the
ball occupy too few pixels in that footage to study error *types* in a meaningful
way — almost everything collapses into one "object too small" bucket.

We switched to `new-workspace-4dtyu/football-players-ball-ojdzs-s4i2s`, which is
closer-range soccer footage. The identical pipeline now scores **85.7% person /
20.0% ball**, landing inside our proposal's expected range (75–85% person,
15–30% ball). Because only the images changed — same model, same settings, same
code — the jump confirms the original low scores came from footage scale, not a
pipeline error, and it gives us footage where distinct failure types (occlusion,
ball-near-feet, frame-edge, distant player, tiny ball) are actually separable.
Changing the dataset is permitted; it is disclosed in our check-in. The original
0% ball result on the old footage is what motivated the switch.

