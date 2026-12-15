# Where does prioritized replay concentrate during observation outages?

**[Interactive demo](https://yankeezee.github.io/RL_project_17/) · [Live ViZDoom](https://oksi.bamsbams.ru/) · [Paper (PDF)](docs/paper.pdf) · [Slides (PPTX)](docs/slides.pptx) · [Data and replication](study/)**

Anastasiia Ianke, Areg Barseghyan and Leon Zhu · Reinforcement Learning, Project 17

A tracking agent keeps acting while observations are missing. Which transitions will it revisit during training? We compared four replay rules in ViZDoom’s `predict_position` task using the same Double DQN learner within each experiment.

**Prioritized experience replay (PER) oversampled outage-tagged transitions in all six L4 training runs.** The extra draws concentrated at the last tagged transition, when observations returned or an episode ended. Grouped PER controlled the overall tagged share. We found no clear evidence that it made the trained policies more robust to longer outages.

## Try it in a browser

1. [Watch the paired recordings](https://yankeezee.github.io/RL_project_17/#vizdoom). Choose a training setting and a scenario, then select **First outage** to pause at the first missed update. The two agents see the same observation schedule while both episodes are active.
2. [Compare hit rates](https://yankeezee.github.io/RL_project_17/#evidence) against clean observations. Switch to the first 200 scenarios to explore forced gaps and independent loss.
3. [Change replay priorities](https://yankeezee.github.io/RL_project_17/#sim) or [simulate L4 and L8](https://yankeezee.github.io/RL_project_17/#channel). These two simulations illustrate the mechanism. The recordings and performance estimates come from the experiments.

The separate [live server](https://oksi.bamsbams.ru/) runs the actual engine with your choice of scenario and channel. The recorded demo works independently of that server.

## What changes during an outage?

L4 and L8 both target 25% missing observations in the long run. A burst lasts **4 or 8 decisions on average**, respectively. The agent receives a short feature history that includes the last known target position and its age. The videos show the observer’s view.

We tag a transition if its current observation or its nonterminal next observation is missing. Three consecutive missing updates can therefore affect four transitions. PER samples by priority across the buffer. Grouped PER first chooses a group in proportion to its size, then samples by priority within that group. We also evaluate uniform replay and a 50/50 uniform–PER mixture.

[![Example of a three-step outage affecting four transitions. Grouping changes their replay probability from 60% to 40%.](paper/overview.png)](paper/overview.pdf)

## Evidence

We trained **36 policies** for 300,000 decisions each. The [Kaggle grid](results/final/) covers four samplers, two training conditions and three seeds. The [Laptop replication](validation/study_l4_20261202/) covers the four samplers under L4 with three other seeds and different learner settings.

During L4 training, PER’s tagged share exceeded time-matched buffer occupancy by **3.12 percentage points on Kaggle** and **2.78 on Laptop**. Grouped PER stayed within 0.06 points in every run. On three fixed Laptop PER buffers, the final transition of a tagged run accounted for 5.74% of stored records and 10.39% of PER draws. Grouping still favored these endpoints within the tagged group.

### Did this improve robustness?

The original L8 evaluation used 100 shared scenarios. Grouped PER led by 4.67 pp on Kaggle and 0.33 pp on Laptop. Both 95% intervals included zero.

We then evaluated **12 frozen policies over 48,000 additional episodes** without retraining. The table uses 1,000 new shared scenarios and three seeds per method and setting. Δ is the Grouped PER hit rate minus the PER hit rate, in percentage points.

| Setting | Observations | PER | Grouped PER | Δ (pp) |
|---|---|---:|---:|---:|
| Kaggle | Clean | 18.60% | 24.00% | +5.40 |
| Kaggle | L8 | 17.23% | 22.30% | +5.07 |
| Laptop | Clean | 16.33% | 15.83% | −0.50 |
| Laptop | L8 | 16.60% | 15.87% | −0.73 |

The Kaggle advantage was already present with clean input. The change in Δ from clean to L8 was **−0.33 pp** on Kaggle (95% interval −3.80 to +3.80) and **−0.23 pp** on Laptop (−2.10 to +1.63). These intervals resample both training seeds and scenarios. More scenarios improve precision for these policies, but each comparison still has only three training seeds per method.

[Hit rates and counts](paper/plot-data/performance.csv) · [Paired contrasts and intervals](paper/plot-data/contrasts.csv) · [Replay allocation](paper/plot-data/allocation.csv) · [Follow-up protocol](study/evaluation/Protocol.md)

## Reproduce the results

From the repository root, use a fresh Python environment. The archived analysis only requires NumPy and pandas. It checks the hashes of 240 trace files, recomputes the statistics and verifies the published tables. Outputs go into a new directory under `runs/`.

```bash
python -m pip install numpy==2.4.2 pandas==2.3.3
python study/reproduce.py
```

See [study/](study/) for the episode design and replication details, and [paper/](paper/) to rebuild the vector figures and the LaTeX report. To preview the static demo, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open <http://127.0.0.1:8000/>.

### Run the learner and live demo

The [tested CPU environment](requirements-tested.txt) used Python 3.13.11 and ViZDoom 1.3.3. The live server also needs Pillow. Run each command from the repository root.

```bash
python -m pip install -r requirements-tested.txt pillow
python -m pytest -q
python live_demo/server.py
```

Open <http://127.0.0.1:8765/> for the live demo. A [Dockerfile](live_demo/Dockerfile) is available with the repository root as the build context.

For a new run with the Laptop learner defaults, use an unused output directory. The [Kaggle notebooks](kaggle/main/) use a separate learning rate and target update schedule.

```bash
python train.py --sampler grouped --condition burst25_L4 --seed 3 --output-dir runs/example
python evaluate.py --checkpoints runs/example --out runs/example-eval.csv --workers 1
```

On Windows with a Unicode project path, prefix the training and evaluation scripts with `python -m tools.run_native` in place of `python`. The [implementation contract](INTEGRATION.md) documents tagging, replay probabilities and diagnostics.

## Repository guide

| Path | Contents |
|---|---|
| [env/](env/) · [networks.py](networks.py) | ViZDoom environment, outage channels and Double DQN |
| [outage_replay/](outage_replay/) · [replay.py](replay.py) | Replay samplers, priority updates and diagnostics |
| [train.py](train.py) · [evaluate.py](evaluate.py) · [paired_stats.py](paired_stats.py) | Training, evaluation and original paired bootstrap |
| [Kaggle checkpoints](results/final/checkpoints/) · [Laptop policies](validation/study_l4_20261202/policies/) | Original weights, with training logs in the corresponding experiment folders |
| [study/](study/) · [paper/](paper/) | Follow-up data, reproducible analyses, LaTeX and figure sources |
| [docs/](docs/) · [live_demo/](live_demo/) | Static study site and optional Python engine service |

The root-level exploratory CSVs, [research log](RESEARCH_LOG.md) and [original proposal](Research_Proposal_RL2026.md) document earlier stages. The linked report and the tables above use the corrected environment and final evaluations.
