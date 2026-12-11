# Contributions — CS117 Final Project, Team 7

Written by the team together. Sources: the "Who did what" item of our check-in
(Nov 17), the commit history, and the presenter split in the speaker notes of
`Team7_final_presentation.pptx`.

**About the commit history.** Up to the final submission, every commit was made by
Rushil Dileep. Check-in code written by others reached the repo through his commits.
Aditya's final-phase code (pipeline A in the README, which produced the slides) was
written Nov 22–23 in his local clone and **was not committed before the deadline**.
He added it on Dec 10 in PR #6, unchanged apart from a data-path fallback, together
with the post-grading README and attribution fixes. Contributions to the final-phase
code were uneven: it was written by Aditya (pipeline A) and Rushil (pipeline B).

## Aditya Jain
- Check-in: wrote the detection, IoU-matching and recall evaluation script
  `src/evaluate_baseline.py` (baseline person 85.7%, ball 20.0%). Claude helped
  fix and debug it. Team contact for the check-in.
- Final phase, pipeline A (every result on slides 2–9), written with Claude Code:
  - `src/analyze_errors.py`: rule-based error taxonomy with priority order and
    frozen thresholds, 640/960/1280 comparison, fixed/introduced misses, bootstrap
    CIs. Ran it on dev and once on test (`results/taxonomy/`).
  - `src/make_figures.py`: all slide figures (`results/figures/`).
  - `scripts/check_split_leakage.py`: 16×16 dHash leakage check
    (`results/split_leakage.json`, slide 4).
  - Ran the AI-assisted visual spot check of 24 misses and 24 FPs (slide 9).
  - Built the deck and wrote the presentation script.
- After grading (PR #6): `src/significance.py` (McNemar test), the `data/sample/`
  copy so experiments run without an API key, the README restructure with the
  Results table, pinned `requirements.txt`, and this file.
- Presentation: title and question slides (1–2), where it still fails (8),
  limitations and next steps (9).

## Michelle Makhija
- Check-in: set up the Roboflow download `scripts/download_data.py` and the class
  mapping (player/referee → `person`, `ball` → COCO `sports ball`), and made the
  dataset switch from `football-players-detection-3zvbc` to
  `football-players-ball-ojdzs` (commit `8fba42b`).
- Presentation: data and baseline (slide 3), pipeline and code map (slide 4),
  error-taxonomy rules (slide 5).

## Rushil Dileep
- Check-in: set up the GitHub repository, ran the baseline, and committed the
  measured results (commits `196bf6c`, `8fba42b`).
- Final phase, pipeline B (supplementary results, PRs #1–#5, Nov 27):
  `src/dump_errors.py`, `scripts/make_montage.py`, `scripts/apply_labels.py`,
  `scripts/make_labeled_montage.py` (150-error manual taxonomy),
  `src/compare_resolution.py` (dev and test), `src/recall_by_size.py`,
  `scripts/check_leakage.py`, and the write-ups `RESULTS.md`, `TAXONOMY.md`,
  `RESOLUTION.md`, `LEAKAGE.md`.
- Maintained the repository and merged all PRs before the deadline.
- Presentation: top misses (slide 6) and the 640 vs 1280 comparison, with
  confidence intervals and the held-out test (slide 7).

## Varun Mehul Nanavati
- Check-in: drafted the error-category definitions and the taxonomy sampling
  plan (at least 100 dev errors, a defined sampling procedure, a priority rule so
  categories don't overlap), recorded in `HANDOFF.md` (commit `8fba42b`, later
  removed in `fbbaade`).
- Produced the final project video. Did not present live.
