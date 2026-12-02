# Held-out evaluation notebook

This folder holds the Kaggle notebook that tests the 24 final policies on the
held-out seeds. It is the last step before the results tables.

**Run it once, and only after the team agrees.** The held-out seeds
(9,000,000 + k) are the final test set. After a result is seen, we must not
change the learner, the runs or the analysis and run again.

## What it does

1. Clones the code at commit `680a144` (the commit used for training) and
   installs ViZDoom 1.3.3.
2. Reads the outputs of the six main-grid notebooks (`kaggle/main/`). They are
   attached as Kaggle "kernel sources", so nothing has to be uploaded by hand.
   For each of the 24 checkpoints it checks the file hash against the notebook
   manifest, and checks the learner (2.5e-4, copy every 250), the 300,000
   decisions, the `training` label and the clean commit. It stops if one of the
   six outputs is missing.
3. Runs `evaluate.py` on:
   - the 24 policies, plus the random agent as a floor;
   - the 4 test conditions from the proposal: clean, indep25, burst25_L4,
     burst25_L8;
   - the same 100 held-out seeds for every policy;
   - 25 × 4 × 100 = 10,000 episodes, on 4 CPUs.
4. Checks the CSV: every policy has every seed in every condition, with no
   duplicates, and the CSV matches its provenance manifest.
5. Runs `paired_stats.py` and saves the text reports:
   - `stats_primary_hit.txt`: the primary comparison. This is grouped minus
     PER hit rate, trained on burst25_L4 and tested on burst25_L8. It gives the
     3 seed-level differences and the bootstrap interval.
   - `stats_all_{hit,return,miss,timeout}.txt`: all planned pairs (grouped vs
     PER, mixture and uniform; mixture vs PER), for both training regimes and
     all test conditions.
   - `stats_summary.txt`: one row per method × training regime × test condition.
6. Writes `heldout_eval_run.json`. It records the input manifest hashes, the
   CSV hash, the report hashes and the timing.

Everything goes to `/kaggle/working/heldout/` (a few MB).

## Why on Kaggle

`evaluate.py` checks that the scenario files have the same hash as during
training. On Windows, `predict_position.cfg` has different line endings, so the
check fails. The evaluation must run on Linux, like the training.

## Commands

```bash
# from the repository root, with the Kaggle token loaded
kaggle kernels push -p kaggle/evaluate
kaggle kernels status lonzhu/rl17-heldout-eval
kaggle kernels output lonzhu/rl17-heldout-eval -p results/heldout
```

Expected run time: about 30 minutes (the setup plus about 10,000 short
episodes on 4 CPUs).

## Rebuild

```bash
python kaggle/evaluate/build_eval.py kaggle/evaluate
```

## Local test

The notebook was tested locally on the small smoke checkpoints. That test used
the pilot seeds (5,000,000 + k), 3 seeds per condition, `--allow-smoke` and
`--allow-partial`. **The held-out seeds were not used.** All the steps passed,
and running it a second time added no episodes.
