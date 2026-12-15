# Reproducing the replay study

Run the following from the repository root with Python 3.13. The full offline analysis uses the original study logs and the archived evaluation traces. It requires no engine, network access or GPU.

```bash
python -m pip install numpy==2.4.2 pandas==2.3.3
python study/reproduce.py
```

Each invocation creates a separate `runs/replication-*/` directory. The script audits the original comparisons, recovers the positions of tagged runs from the Laptop snapshots, verifies the trace hashes and recomputes the follow-up statistics. It compares all 19 CSVs in [paper/plot-data](../paper/plot-data/) and [study/data](data/) against the new outputs. The per-episode table is saved as `evaluation/episodes.csv.gz` inside the new directory. Use [the paper instructions](../paper/) for typesetting and figure generation.

## Episode accounting

All 12 networks trained under L4. The Kaggle and Laptop settings each contribute three PER and three Grouped PER networks. IDs are matched across methods.

| Scenario IDs | Conditions | Episodes |
|---|---|---:|
| 9,100,000–9,100,999 | Clean and L8 | 24,000 |
| 9,100,000–9,100,199 | L4, four independent loss rates and five forced gap durations | 24,000 |

The 200-ID analysis reuses the corresponding clean and L8 rows. Adding those rows again would double count episodes. The original 100-ID test is separate. See the [protocol](evaluation/Protocol.md), [policy manifest](evaluation/manifest.json), [trace checksums](evaluation/shards.json) and [validation runs](evaluation/audit.json).

## Inputs and outputs

- [replay_audit.py](replay_audit.py) reads the original [Kaggle](../results/final/) and [Laptop](../validation/study_l4_20261202/) results. [buffers/analysis.py](buffers/analysis.py) assesses the position of transitions within contiguous tagged runs.
- [evaluation/](evaluation/) contains 240 compressed NumPy archives. Each covers one training seed and a block of 25 scenario IDs. [summarize.py](evaluation/summarize.py) checks the episode masks and computes paired contrasts.
- [phase_inference.py](phase_inference.py) resamples scenarios with the same networks held fixed. This is a separate recovery analysis from the crossed intervals for hit rates.
- [collect.py](collect.py) builds the allocation, training and priority tables. [The site builder](../scripts/build_demo_data.py) combines the paper CSVs with [the matched video metadata](../validation/defense_20261202/videos/). Run `python scripts/build_demo_data.py` from the repository root to regenerate the site data.

## Running the engine again

The original runner is kept byte-for-byte to match its manifest. To evaluate the frozen policies again, use the [tested dependencies](../requirements-tested.txt), set the environment variable `RL_REPO` to the absolute repository root, and copy only `run.py`, `summarize.py` and `Protocol.md` from [evaluation/](evaluation/) to an empty directory. From that directory run the following.

```bash
python -B run.py --workers 4
python -B summarize.py
```

A rerun in a directory with prior shards resumes that evaluation. Keep the archived inputs separate. The original runs used ViZDoom 1.3.3 on Windows with CPU PyTorch. The manifest checks model, environment and scenario provenance.
