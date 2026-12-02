# Team update: training budget and learner settings (1-2 December 2026)

> **Update, 2 December evening:** the 24 main runs and the held-out evaluation are
> done. See [`WORK_SUMMARY_1-2_DECEMBER_2026.md`](WORK_SUMMARY_1-2_DECEMBER_2026.md)
> and [`../results/final/README.md`](../results/final/README.md).

Written by Leon. This note explains, in simple words, what I did in the last two
days and what we decided. The full details, numbers and rules are in
[`BUDGET_DECISION.md`](BUDGET_DECISION.md). The short history is in
[`../RESEARCH_LOG.md`](../RESEARCH_LOG.md).

## Short version

- **Budget:** keep **300,000 decisions per run**, as in the proposal. 200k is not
  enough: the agents are still improving between 200k and 300k.
- **Learner:** the proposal learner barely learns under outages. After a fair
  search, we change **two settings, for every method**:
  - learning rate: **1e-4 → 2.5e-4**
  - target network copy: **every 1,000 → every 250** optimizer steps
- Everything else stays as in the proposal (network, gamma, loss, buffer, batch,
  exploration, one update every 4 decisions, 300k budget).
- **We need your OK** on this change before we launch the 24 main runs.

## Why we had to check this

The common pilot (100k decisions per sampler) showed that the agents were still
at the level of a **random agent**. A random agent hits the target about 6-7 % of
the time. So we did not know if 300k decisions would be enough, or if the agent
could learn at all.

For each check below, I **wrote the rule for the decision before running it**, in
`BUDGET_DECISION.md`. Then I ran it and applied the rule as written. This avoids
choosing the rule after seeing the results.

All checks ran on **Kaggle** (free CPU sessions, 4 CPUs each). One 300k run takes
about 21-26 minutes there, much faster than on Windows. All these runs are
labelled `pilot`: they are **not** final models, and they **never** used the
held-out test seeds.

## What I did, step by step

### Step 1: budget check (200k vs 300k)

- One agent: uniform replay, burst outages, seed 0.
- Result: hit rate **0.09 at 200k** and **0.10 at 300k**. To count as "learning",
  it needed at least **0.15** (a level a random agent almost never reaches).
- Conclusion: **no clear learning**. We could not choose a budget yet.

### Step 2: was it just one bad run?

Four more 300k runs, same proposal learner:

| run | hit rate |
|---|---|
| uniform, bursts, seed 1 | 0.11 |
| uniform, bursts, seed 2 | 0.10 |
| uniform, **no outages**, seed 0 | **0.23** |
| PER, bursts, seed 0 | **0.17** |

- Seed 0 was not unlucky: all three uniform runs under bursts stay near random.
- The agent **can** learn (0.23 without outages), but slowly.
- All learning curves were still going up at 300k, so **200k is too short**.

### Step 3: first try with a faster learner

- I tried learning rate 5e-4 and target copy every 250 steps, for all samplers.
- Result on seed 0: 0.21 / 0.26 / 0.19 / 0.26. Much better.
- **Problem:** I found it by looking at seed 0, which is also a seed of the main
  runs. The proposal says tuning seeds and final seeds must be **separate**. So
  this result alone was not allowed to decide.

### Step 4: project review

I re-read all project documents to check that we follow the proposal. I found
these issues and wrote them in `BUDGET_DECISION.md`:

1. **Seeds:** the pilot and the first checks trained on the main-run seeds (0-2).
   I fixed this with steps 5 and 6, which use separate seeds.
2. **Evaluation must run on Linux (Kaggle).** `evaluate.py` checks file hashes,
   and the scenario file has different line endings on Windows. Checkpoints
   trained on Kaggle fail this check on Windows.
3. **Replay logs:** the proposal says we publish them. Pilot notebooks deleted
   them to save space, but the **main runs must keep them**.

### Step 5: confirmation on separate seeds

- I retrained with training seed 10 (not used by the main runs) and selected on
  the **pilot seeds**, the seed range that `env/seeds.py` reserves for tuning.
- Random agent on these seeds: 0.074, so the "learning" level is **0.17**.

| run | proposal learner | 5e-4 / 250 |
|---|---|---|
| uniform, bursts | 0.12 | 0.15 |
| PER, bursts | 0.08 | 0.28 |
| grouped, bursts | 0.10 | 0.12 |
| uniform, no outages | 0.04 | 0.23 |

- The new learner is better in all 4 cases (+0.11 on average).
- But only 2 of 4 runs reached 0.17, and the rule needed 3 of 4. **The rule
  failed**, so this setting was **not** adopted.

### Step 6: sensitivity analysis (this decides)

Instead of testing only one guess, I tested a small grid. This is the **final
decision**.

- 4 learning rates x 3 target copy intervals = **12 settings**.
- For each setting: uniform and PER under bursts, 2 training seeds (20 and 21,
  not used by the main runs), which makes **48 runs** in total.
- I did not use grouped or mixture for the choice, so the choice cannot favour
  the method we are testing.
- Score = mean hit rate on the 100 pilot seeds.

| learning rate / target copy every | 1000 | 250 | 100 |
|---|---|---|---|
| 1e-4 (proposal) | 0.085 | 0.155 | 0.133 |
| **2.5e-4** | 0.175 | **0.233** | 0.160 |
| 5e-4 | 0.168 | 0.165 | 0.172 |
| 1e-3 | 0.118 | 0.105 | 0.167 |

- Rule written before: take the best setting if it beats the proposal by at least
  0.05.
- Best: **2.5e-4 with a copy every 250 steps**: 0.233, with all 4 runs above
  0.17. That is +0.148 over the proposal. **Adopted.**
- The proposal setting is the **worst** of the 12.

**Be careful when writing the report:**

- The results are noisy. One run has an uncertainty of about ±0.04, and picking
  the best of 12 settings makes the winner look a bit better than it really is.
- The chosen setting was not re-tested on other seeds. The **main runs**,
  evaluated on the held-out seeds, will be its first independent test.
- In the report, we must say that we changed the proposal learner, and point to
  `BUDGET_DECISION.md` for the reasons.

## What happens next

1. **Team:** please confirm the learner change (2.5e-4, copy every 250 steps).
2. **Main runs (24):** 4 samplers x 2 regimes x 3 seeds (0, 1, 2), 300k
   decisions each, on Kaggle. The six Kaggle notebooks are ready in
   `kaggle/main/` (how to launch: `kaggle/main/README.md`). Four runs fit in one session, with up to 5 sessions
   at the same time, so this takes about 1-1.5 hours in total. We keep the replay
   logs. `train.py` has no command-line flag for these two settings, so we pass
   them to `train()` directly:

   ```bash
   python -c "from train import train; train(seed=0, sampler='uniform', condition='burst25_L4', total_steps=300_000, experiment_kind='training', output_dir='runs/ddqn_uniform_burst25_L4_seed0', lr=2.5e-4, target_sync_every=250)"
   ```

   No source file changes, so the provenance checks stay valid. Each run's
   config file records `learning_rate` and `target_sync_every`.

   **Replay logs:** we keep one line for **every** update, because the main
   measurement (does PER over-sample outages?) adds up the draws of all updates.
   One run makes a log of about 125 MB, so the notebook compresses it with gzip
   after training (about 22 MB, nothing is lost). Before running
   `scripts/plot_diagnostics.py`, decompress it with `gunzip`.
3. **Evaluation:** on Kaggle (Linux), on the held-out seeds, later.
4. **Docs to update after your OK:** the README (learner and budget lines) and
   `docs/RESEARCH_DRAFT.md` section 2.2.

## Where the files are

- Rules and full results: [`BUDGET_DECISION.md`](BUDGET_DECISION.md)
- Short history: [`../RESEARCH_LOG.md`](../RESEARCH_LOG.md)
- Kaggle notebooks: `kaggle/` (budget check, diagnostic, learner check,
  confirmation, and `kaggle/sweep/` for the 12 settings)
- Raw outputs (CSV, JSON, checkpoints): on Leon's computer in `results/lz/`.
  This folder is not in git because it is large (about 8 GB for the sweep). Ask
  me if you need a file.
