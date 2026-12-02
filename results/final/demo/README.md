# Side-by-side L8 demo: grouped vs PER

This guide is for recording a short video of the grouped agent and the PER agent
on the **same** held-out test episode with L8 bursts (25 % of frames lost, in
bursts of mean length 8). It is an illustration only; the results are in
`../report/`.

## Which agents

- Both agents were trained with L4 bursts, which is the training regime of the
  primary comparison. Both use **training seed 0**, the first seed, chosen
  before looking at any episode.
- `results/final/checkpoints/ddqn_grouped_burst25_L4_seed0.pt`
- `results/final/checkpoints/ddqn_per_burst25_L4_seed0.pt`

## Which test episodes

We kept only the episodes where **both** agents lose at least 20 % of their
frames. In the other episodes, the agents often fire before any frame is lost,
so the video would show nothing about outages. The results below are from
`../heldout/eval_heldout.csv`. `watch.py` reproduced the outcome, the return,
the length and the lost-frame share of the three suggested seeds exactly.

| test seed | grouped | PER | why show it |
|---|---|---|---|
| **9000087** | hit (16 steps, 31 % lost) | miss (16 steps, 31 % lost) | grouped hits, PER misses; same length and same lost frames |
| **9000072** | miss (16 steps, 62 % lost) | hit (13 steps, 54 % lost) | the opposite case, for balance |
| **9000016** | hit (10 steps, 50 % lost) | hit (12 steps, 42 % lost) | both hit |

Other seeds that match the 20 % filter, with at least one hit:
9000005, 9000024, 9000035, 9000047, 9000064, 9000070, 9000091, 9000093, 9000099.

**Please show the overall picture, not only the favourable case.** With
training seed 0 on L8:

- Over the 100 test seeds, grouped hit and PER did not in 18 episodes; PER hit
  and grouped did not in 13.
- Among the 12 episodes with heavy frame loss for both agents and at least one
  hit, PER hits in 9 and grouped in 4 (both hit in one of them).
- The overall result (3 training seeds) is +0.047 for grouped, and it is **not
  significant** (95 % CI [−0.043, +0.140]).

If the video shows 9000087 alone, it must say that this is one chosen example.
A fair video shows 9000087 and 9000072, or adds a caption with the numbers above.

## Ready-made videos (GIF)

`make_demo_gif.py` already made the three side-by-side videos. No game window
is used: the frames are read from ViZDoom's screen buffer at the native 320x240
resolution, one per decision, enlarged 2x. A red banner marks each step where the
agent's observation is lost. Each episode was checked against
`eval_heldout.csv`: same outcome, return, length and lost-frame share.

| file | content |
|---|---|
| `demo_L8_seed9000087.gif` | grouped hits, PER misses. PER fires at step 3 while its observation is lost |
| `demo_L8_seed9000072.gif` | the opposite: PER hits, grouped misses |
| `demo_L8_seed9000016.gif` | both hit |

Rebuild: `python results/final/demo/make_demo_gif.py 9000087 9000072 9000016`.
The same balance rule applies: do not show 9000087 alone without the numbers above.

## How to record from the game window

Run from the repository root on a machine with ViZDoom installed. One window
opens per command, and the same `--seed` gives the same target motion and the
same lost frames. Record the two windows next to each other, for example by
running the two commands in two terminals at the same time.

```bash
python watch.py --checkpoint results/final/checkpoints/ddqn_grouped_burst25_L4_seed0.pt \
    --condition burst25_L8 --seed 9000087 --episodes 1 --delay 0.25
python watch.py --checkpoint results/final/checkpoints/ddqn_per_burst25_L4_seed0.pt \
    --condition burst25_L8 --seed 9000087 --episodes 1 --delay 0.25
```

- `--delay` sets the seconds between steps; 0.25 is slow enough to follow.
- The terminal prints the result, the number of steps and the share of lost
  frames.
- `--no-window` runs without the game window, which is useful to check a seed
  quickly.

The game window shows the real scene, not what the agent observes: the agent
sees target positions only on delivered frames. A caption such as "frames lost
in bursts: the agent sees nothing during a burst" helps the viewer.
