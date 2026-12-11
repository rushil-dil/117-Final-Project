# CS117 Final Project — Team 7: Where does YOLO11n fail on soccer footage?

Members: Aditya Jain, Michelle Makhija, Rushil Dileep, Varun Mehul Nanavati

## Summary

We ask what mistakes a pretrained YOLO11n detector makes on soccer footage, how
common each type is, and whether raising the input resolution reduces the most
common one. We run the COCO-pretrained model with no training, match its detections
to ground truth, sort a seeded random sample of 150 of the 771 dev-split errors into
a non-overlapping error taxonomy, and rerun every image at 1280 instead of 640.
YOLO11n finds people well (85.7% dev / 89.1% held-out test recall) but misses most
balls (20.0% / 18.3%). Going to 1280 raises ball recall to 28.3% / 23.5%, but the
gain is not statistically significant (exact McNemar p = 0.14 / 0.34), and it
doubles person false positives.

## Code map

Every file below is ours. Some were written with Claude Code; "Borrowed code,
models, and data" lists which ones, and what we used from outside.

| Path | What it does |
|------|--------------|
| `src/evaluate_baseline.py` | Runs YOLO11n on a split, merges player/referee/keeper into `person`, greedy IoU matching (0.5 person / 0.3 ball), writes recall, miss and false-positive counts to JSON. The other `src/` scripts import its matching code. |
| `src/dump_errors.py` | Reruns the baseline and saves every error (miss or false positive) as an image crop plus a row in `errors.csv`. |
| `src/compare_resolution.py` | Runs every image at imgsz 640 and 1280 and records, per ground-truth box, whether it was matched at each. Reports misses fixed, misses introduced, missed at both, and false positives at each resolution (Table 2). |
| `src/recall_by_size.py` | Bins ground-truth boxes by pixel height, computes recall per bin, class and resolution, and draws the recall-vs-size plot. Also writes the per-box CSV used by `significance.py`. |
| `src/significance.py` | Exact McNemar test of the 640 → 1280 recall change, plus 95% Wilson intervals for recall. Reads the saved per-box CSV, so it needs no dataset or model. |
| `scripts/download_data.py` | Downloads the Roboflow dataset in YOLOv8 format into `datasets/` (git-ignored). |
| `scripts/make_montage.py` | Draws the seeded random sample of 150 errors (seed 117) and tiles their crops into review pages; writes `sample.csv`. |
| `scripts/apply_labels.py` | Holds the category label for each of the 150 sampled errors; writes `labeled_sample.csv` and the Table 1 tally `taxonomy_counts.csv`. |
| `scripts/make_labeled_montage.py` | Renders the sampled crops captioned with their assigned category, for human review of the labels. |
| `scripts/check_leakage.py` | Checks the train/valid/test split for near-duplicate frames (frame-index adjacency and 8×8 dHash). |
| `results/` | Saved outputs behind every reported result (see the Results table). |
| `RESULTS.md`, `TAXONOMY.md`, `RESOLUTION.md`, `LEAKAGE.md` | Write-ups of each result: one-page summary, taxonomy definitions and priority rule, resolution analysis, leakage analysis. |

## Borrowed code, models, and data

| What | Link | How we used it |
|------|------|----------------|
| YOLO11n pretrained weights (`yolo11n.pt`, COCO) | <https://docs.ultralytics.com/models/yolo11/> | The detector we evaluate, used as-is with no fine-tuning. Ultralytics downloads the weights automatically on first run. We use COCO class 0 (`person`) and 32 (`sports ball`). |
| Ultralytics library | <https://github.com/ultralytics/ultralytics> | Model loading and inference (`YOLO(...).predict`). Installed from pip, not modified. |
| Soccer dataset: `football-players-ball-ojdzs-s4i2s`, v2 (Roboflow Universe) | <https://universe.roboflow.com/new-workspace-4dtyu/football-players-ball-ojdzs-s4i2s> | Images and ground-truth boxes for all experiments. We use only `valid` (dev) and `test`; `train` is unused because we do not train. |
| Roboflow Python SDK | <https://github.com/roboflow/roboflow-python> | Used by `scripts/download_data.py` to download the dataset. Not modified. |
| Okabe-Ito colour-blind-safe palette | <https://jfly.uni-koeln.de/color/> | Line colours in the recall-vs-size plot. |
| Earlier dataset (dropped): `football-players-detection-3zvbc` | <https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc> | Used only for the proposal-era run that motivated switching datasets (see "Why we switched datasets"). No results from it are in `results/`. |

No third-party code is copied into this repository, so there is no `third_party/`.

**AI tools.** We used **Claude Code** (Anthropic), <https://claude.com/claude-code>.
The team chose the method, settings and categories, and checked outputs. One example,
reported at check-in: on the first dataset, ball recall came back 0% and Claude said
it was a pipeline bug in the `ball` → `sports ball` mapping. We checked the mapping
ourselves and it was correct. The highest `sports ball` confidence on any image was
0.123, below our 0.25 threshold, so the ball was simply too small. That is why we
switched datasets.

| File | How Claude / Claude Code was used |
|------|-------------|
| `src/evaluate_baseline.py` | Written by Aditya. Claude was used to fix and debug it (check-in item 6). |
| `scripts/download_data.py` | Assisted: helped automate the Roboflow download and class mapping. |
| `src/dump_errors.py` | Substantially written by Claude Code (error dumping and cropping). |
| `src/compare_resolution.py` | Substantially written by Claude Code (640 vs 1280 per-box comparison). |
| `src/significance.py` | Substantially written by Claude Code (McNemar test, added after grading). |
| `README.md`, `RESULTS.md`, `TAXONOMY.md`, `RESOLUTION.md`, `LEAKAGE.md` | Drafted by Claude Code, then edited by the team. |
| Error-category labels in `scripts/apply_labels.py` | Claude assigned the 150 category labels by reviewing each crop against the definitions in `TAXONOMY.md`. The planned human re-labeling check (two members re-labeling ~30 crops) was not completed, so treat Table 1 as an AI-assisted first pass. |

Written by the team without substantial AI code: `src/recall_by_size.py`,
`scripts/make_montage.py`, `scripts/make_labeled_montage.py`,
`scripts/check_leakage.py`, and the code (not the labels) of `scripts/apply_labels.py`.

## Setup and experiments

Tested with Python 3.12 on macOS, CPU only.

```bash
git clone https://github.com/rushil-dil/117-Final-Project.git
cd 117-Final-Project
python3 -m pip install -r requirements.txt
```

**Data.** The dataset is public on Roboflow Universe, but Roboflow requires a free
account and API key to download it (no plain public link is available). Sign up at
<https://app.roboflow.com>, copy your key from Settings → API Keys, then:

```bash
ROBOFLOW_API_KEY=your_key python3 scripts/download_data.py
```

This writes `datasets/football-players-ball-ojdzs/` (149 valid, 148 test, 1190
train images). `yolo11n.pt` (about 5 MB) downloads automatically on first use.

**Experiments.** Each command runs on its own; outputs go to `results/`. Each split has about
150 images, so no reduced "quick" version is needed.

```bash
# 1. Baseline recall (imgsz 640)
python3 src/evaluate_baseline.py --split valid --out results/baseline_valid_ojdzs.json

# 2. Error taxonomy (Table 1): dump all errors, sample 150, apply labels
python3 src/dump_errors.py --split valid
python3 scripts/make_montage.py --errors results/errors_valid_640 --sample 150 --seed 117
python3 scripts/apply_labels.py

# 3. Resolution comparison 640 vs 1280 (Table 2), dev then held-out test
python3 src/compare_resolution.py --split valid --out results/resolution_compare_valid.json
python3 src/compare_resolution.py --split test  --out results/resolution_compare_test.json

# 4. Recall vs object size (plot + per-box CSV)
python3 src/recall_by_size.py --split valid
python3 src/recall_by_size.py --split test

# 5. Significance of the 640 -> 1280 change (no dataset needed; reads step 4's CSV)
python3 src/significance.py --split valid
python3 src/significance.py --split test

# 6. Train/valid/test leakage check
python3 scripts/check_leakage.py
```

Image crops and montage pages are git-ignored because they are regenerable. Every
numeric output and both plots are committed.

## Results

Slide numbers follow the presenter assignments in `CONTRIBUTIONS.md`.

| Result (slide) | Value | Produced by | Saved output |
|----------------|-------|-------------|--------------|
| Baseline recall, dev (slide 3; also check-in 2b) | person 85.7% (1599/1867), ball 20.0% (24/120); FPs 404 / 3 | `python3 src/evaluate_baseline.py --split valid` | `results/baseline_valid_ojdzs.json` |
| Baseline recall, held-out test (slide 7) | person 89.1%, ball 18.3% | `python3 src/compare_resolution.py --split test` (`recall_low`) | `results/resolution_compare_test.json` |
| Total dev errors (slides 3, 5) | 771 = 268 + 404 person, 96 + 3 ball | `python3 src/dump_errors.py --split valid` | `results/errors_valid_640/errors.csv` |
| Table 1: error taxonomy, 150 sampled errors (slides 5, 6) | fp_unlabeled_person 37%, occluded_player 27%, tiny_ball 13%, fp_duplicate_player 10%, other 13% | `make_montage.py --sample 150 --seed 117`, then `apply_labels.py` | `results/errors_valid_640/taxonomy_counts.csv`, `labeled_sample.csv`, `sample.csv` |
| Table 2: 640 vs 1280, dev (slide 6) | ball 20.0% → 28.3% (24 fixed, 14 introduced); person 85.7% → 85.8% (96 / 93); FPs 404 → 825 person, 3 → 21 ball | `python3 src/compare_resolution.py --split valid` | `results/resolution_compare_valid.json` |
| Table 2: 640 vs 1280, held-out test (slide 7) | ball 18.3% → 23.5% (17 / 11); person 89.1% → 88.5% (79 / 89); FPs 189 → 458, 6 → 16 | `python3 src/compare_resolution.py --split test` | `results/resolution_compare_test.json` |
| Statistical significance of 640 → 1280 (slide 7) | Exact McNemar: ball p = 0.143 dev / 0.345 test; person p = 0.884 / 0.488. None significant at 0.05. | `python3 src/significance.py --split valid` (and `--split test`) | `results/significance_valid.json`, `results/significance_test.json` |
| Persistent errors, missed at both resolutions (slide 8) | dev: 172 person, 72 ball; test: 134 person, 77 ball | `python3 src/compare_resolution.py --split {valid,test}` (`miss_both`) | `results/resolution_compare_{valid,test}.json` |
| Figure: recall vs object height | person 68.7% at 30–45 px → 93.6% at 90+ px; ball boxes all under 30 px | `python3 src/recall_by_size.py --split valid` (and `--split test`) | `results/recall_by_size_valid.png`, `.csv`, `.boxes.csv` (and `_test`) |
| Leakage check (limitations, slide 9) | One match, random frame split; 16 valid↔test near-duplicate pairs (15 of 148 test images) | `python3 scripts/check_leakage.py` | `results/leakage_report.json` |

**What the results mean**
- **The ball is the real failure.** About 80% of balls are missed, and nearly every
  ball is under 20 px tall.
- **Resolution helps the ball a little, not people.** 1280 raises ball recall by 5–8
  points, but McNemar's test cannot rule out chance at this sample size (38 and 28
  balls changed outcome). Person recall does not move. The dominant person failure is
  occlusion, and more pixels do not fix that.
- **Resolution costs precision.** False positives roughly double for people.
- **Many "false positives" are labeling gaps.** 37% of sampled errors are real
  people (staff, substitutes) that the dataset never labeled.

**Caveats.** The test split was evaluated with the shipped random split. The 15 test
images with a near-duplicate in dev were not removed, so test numbers are slightly
optimistic (`LEAKAGE.md`). Table 1 labels are AI-assigned and not yet human-verified.
Details: `RESULTS.md`, `TAXONOMY.md`, `RESOLUTION.md`, `LEAKAGE.md`.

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

