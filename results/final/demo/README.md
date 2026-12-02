# Side-by-side L8 demo: grouped vs PER

Two short videos of the grouped agent and the PER agent on the **same**
held-out test episode with L8 bursts (25 % of images lost, in bursts of mean
length 8). They are an illustration only; the results are in `../report/`.

## Agents

- Both agents were trained with L4 bursts, which is the training regime of the
  primary comparison. Both use **training seed 0**, the first seed, chosen
  before looking at any episode.
- `results/final/checkpoints/ddqn_grouped_burst25_L4_seed0.pt`
- `results/final/checkpoints/ddqn_per_burst25_L4_seed0.pt`

## How the episodes were chosen

The agent has **one rocket**. The rocket leaves the launcher about 2 decisions
(8 game tics) after FIRE is pressed. A lost image matters only if it happens
**before the shot**, so we used this criterion: at least one image is lost among
the 4 observations the agent sees (its input history) when it first presses
FIRE.

We replayed all 100 held-out L8 seeds for both agents. The outcomes are
identical to `eval_heldout.csv`.

- In **77 of 100** episodes, neither agent's shot is affected: the bursts come
  after the shot, or not at all.
- Only grouped's shot is affected in 15 episodes, and only PER's in 3.
- **Both** shots are affected in only **5** episodes:

| seed | images lost | grouped: FIRE → rocket | PER: FIRE → rocket | result |
|---|---|---|---|---|
| **9000087** | steps 2-6 | step 6 → 8 | step 3 → 5 | **grouped hits**, PER misses |
| **9000099** | steps 2-12 | step 13 → 15 | step 2 → 4 | grouped misses, **PER hits** |
| 9000093 | steps 3-7 (and later bursts) | step 25 → 27 | step 3 → 5 | grouped misses, PER hits |
| 9000035 | steps 2-19 (and later bursts) | step 42 → 44 | step 6 → 8 | grouped misses, PER hits |
| 9000079 | steps 14-20 | step 18 → 20 | step 23 → 25 | both miss |

So among the episodes where the burst really affects both shots, PER hits 3
times and grouped once. The overall result (3 training seeds) is +0.047 for
grouped and is **not significant** (95 % CI [−0.043, +0.140]).

## The videos

| file | what happens |
|---|---|
| `demo_L8_seed9000087.gif` | Same burst for both agents (steps 2-6). PER fires blind at step 3 and misses. Grouped presses FIRE at the last lost step (6); its rocket leaves at step 8, after the images are back, and hits. |
| `demo_L8_seed9000099.gif` | Same burst for both agents (steps 2-12). PER fires blind at step 2 and hits. Grouped waits until the images are back, fires at step 13 and misses. |

**Show both videos together.** Each alone gives a one-sided picture. Together
they show the same situation (a burst at the start of the episode) with opposite
outcomes.

In the videos:
- the game image is the real scene, not what the agent receives;
- a red banner marks the steps where the agent's observation is lost (it then
  keeps the last target position it saw);
- the timeline under each agent shows every decision (grey = image seen, red =
  lost), with a triangle when FIRE is first pressed and an orange dot when the
  rocket leaves;
- each episode was checked against `eval_heldout.csv` (outcome, return, length,
  lost-image share).

Rebuild: `python results/final/demo/make_demo_gif.py 9000087 9000099` (no game
window needed). The frames come from ViZDoom's screen buffer at the native
320x240 resolution, one per decision, enlarged 2x.

## Watching in the game window

```bash
python watch.py --checkpoint results/final/checkpoints/ddqn_grouped_burst25_L4_seed0.pt \
    --condition burst25_L8 --seed 9000087 --episodes 1 --delay 0.25
python watch.py --checkpoint results/final/checkpoints/ddqn_per_burst25_L4_seed0.pt \
    --condition burst25_L8 --seed 9000087 --episodes 1 --delay 0.25
```

The same `--seed` gives the same target motion and the same lost images.
`--no-window` prints the result without opening the game.
