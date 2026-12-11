# Contributions — CS117 Final Project, Team 7

Written by the team together. Sources: the "Who did what" item of our project
check-in (Nov 17), the commit history, and the presenter assignments in
`Team7_final_presentation.pptx` (submitted separately).

**Commit history.** Rushil Dileep made all commits up to the final submission,
including the merges of PRs #1–#5, so files written by other members reached the
repository through his commits. Each file a member wrote is listed in their section
below. After the check-in, all analysis code was committed by Rushil on Nov 27
(commits `c7daa68`, `0a126ea`, `d9f1b36`, `10344fc`, `e13006e`). Fixes made after
grading are Aditya's commit `83ff1d0` (PR #6).

## Aditya Jain
- Wrote the detection, IoU-matching and recall evaluation script,
  `src/evaluate_baseline.py`, which produced the check-in baseline (person 85.7%,
  ball 20.0%). Its matching code is reused by `dump_errors.py`,
  `compare_resolution.py` and `recall_by_size.py`. Claude helped fix and debug it
  (see AI tools in the README).
- Team contact for the project check-in.
- After grading (PR #6): wrote `src/significance.py` and
  `results/significance_{valid,test}.json` (exact McNemar test for slide 7),
  restructured `README.md` into the required five sections with the Results table,
  and pinned `requirements.txt`. Done with Claude Code.
- Presentation: slides 1, 2, 8, 9 (intro, research question and metric,
  persistent errors missed at both resolutions, limitations and future work).

## Michelle Makhija
- Set up the Roboflow download (`scripts/download_data.py`) and the dataset
  class mapping (person/referee/keeper → `person`, `ball` → COCO `sports ball`).
- Made the dataset switch from `football-players-detection-3zvbc` to
  `football-players-ball-ojdzs` (commit `8fba42b`; see "Why we switched datasets"
  in the README).
- Presentation: slides 3, 4, 5 (baseline results, method and code map,
  error-taxonomy rules).

## Rushil Dileep
- Set up the GitHub repository, ran the baseline, and committed the measured
  results (commits `196bf6c` and `8fba42b`; `results/baseline_valid_ojdzs.json`).
- Committed and integrated all post-check-in analysis code and results (PRs #1–#5):
  - Error taxonomy: `src/dump_errors.py`, `scripts/make_montage.py`,
    `scripts/apply_labels.py`, `scripts/make_labeled_montage.py`,
    `results/errors_valid_640/`, `TAXONOMY.md`
  - Resolution comparison, dev and held-out test: `src/compare_resolution.py`,
    `results/resolution_compare_{valid,test}.json`, `RESOLUTION.md`
  - Recall-vs-size plot: `src/recall_by_size.py`, `results/recall_by_size_*`
  - Leakage check: `scripts/check_leakage.py`, `results/leakage_report.json`,
    `LEAKAGE.md`
  - Slide-ready summary: `RESULTS.md`
- Presentation: slides 6, 7 (top misses and the 640 vs 1280 comparison,
  statistical significance and held-out test set).

## Varun Mehul Nanavati
- Drafted the error-category definitions and the taxonomy sampling plan: at least
  100 dev errors, a defined sampling procedure, and a priority rule so categories
  don't overlap. Recorded in `HANDOFF.md` (commit `8fba42b`; the file was removed
  later, in `fbbaade`).
- Produced the final project video (not part of the live presentation).
