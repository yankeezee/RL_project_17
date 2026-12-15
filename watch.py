"""Watch an agent play in the ViZDoom window.

Examples:
    python watch.py --agent random
    python watch.py --agent random --condition burst25_L8 --episodes 10
    python watch.py --checkpoint results/final/checkpoints/ddqn_grouped_burst25_L4_seed0.pt \
        --condition burst25_L8 --seed 9000003 --episodes 1

With --checkpoint the trained network plays greedily (the action with the highest
Q-value), exactly as in evaluate.py. The same --condition and --seed give the same
target motion and the same lost frames, so two agents can be compared side by side.
"""
import argparse
import time

from agents import AGENTS, make_agent
from env import PredictPositionEnv, make_outage

parser = argparse.ArgumentParser()
parser.add_argument("--agent", default="random", choices=list(AGENTS))
parser.add_argument("--checkpoint", help="trained .pt file; plays greedily instead of --agent")
parser.add_argument("--condition", default="clean",
                    choices=["clean", "indep25", "burst25_L4", "burst25_L8"])
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--seed", type=int, default=1000, help="seed of the first episode")
parser.add_argument("--delay", type=float, default=0.1, help="seconds between steps")
parser.add_argument("--no-window", action="store_true", help="run without the game window")
args = parser.parse_args()


def load_checkpoint(path):
    import torch
    from networks import DEVICE, as_tensor, mlp
    from env.doom_env import N_ACTIONS, OBS_SIZE
    q_net = mlp(OBS_SIZE, N_ACTIONS)
    q_net.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    q_net.eval()

    @torch.no_grad()
    def act(obs):
        return int(q_net(as_tensor(obs).unsqueeze(0)).argmax(dim=1).item())
    return act


act = load_checkpoint(args.checkpoint) if args.checkpoint else make_agent(args.agent).act
name = args.checkpoint or args.agent
env = PredictPositionEnv(outage=make_outage(args.condition), render=not args.no_window)

print(f"{name} | condition {args.condition}")
hits = 0
for ep in range(args.episodes):
    seed = args.seed + ep
    obs = env.reset(seed=seed)
    done, total = False, 0.0
    while not done:
        obs, reward, done, info = env.step(act(obs))
        total += reward
        if not args.no_window:
            time.sleep(args.delay)
    hits += info["hit"]
    result = "hit" if info["hit"] else ("timeout" if info["timeout"] else "miss")
    print(f"seed {seed}: {result:7s} | return {total:+.3f} | steps {info['t']} "
          f"| lost frames {info['missing_fraction']:.2f}")
    if not args.no_window:
        time.sleep(0.5)

print(f"\nhit rate: {hits}/{args.episodes}")
env.close()
