"""Play games with a trained Pong agent and report its score.

    python test_pong.py                       # 20 games, prints the scores
    python test_pong.py --render --games 1    # watch one game
    python test_pong.py --gif pong.gif        # save the first game as a GIF
"""
import argparse

import numpy as np
import torch

import dqn_model
import wrappers

DEFAULT_MODEL = "pong_dqn.pt"


def load_agent(path):
    """Return (network, env_frameskip) for a new or an original checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in ckpt:
        weights, frameskip = ckpt["model"], ckpt["env_frameskip"]
    else:   # the 2025 file: only weights, trained with the double frame skip
        weights, frameskip = ckpt, 4
    hidden, n_actions = weights["fc.0.weight"].shape[0], weights["fc.2.weight"].shape[0]
    net = dqn_model.DQN((4, 84, 84), n_actions, hidden)
    net.load_state_dict(weights)
    return net.eval(), frameskip


@torch.no_grad()
def play_game(env, net, rng, seed=None, epsilon=0.0, device="cpu", frames=None):
    state, _ = env.reset(seed=seed)
    score, over = 0.0, False
    while not over:
        if rng.random() < epsilon:
            action = int(rng.integers(env.action_space.n))
        else:
            q = net(torch.as_tensor(state, device=device).unsqueeze(0))
            action = int(q.argmax(1).item())
        state, reward, terminated, truncated, _ = env.step(action)
        score += reward
        over = terminated or truncated
        if frames is not None:
            frames.append(env.render())
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--env", default="ALE/Pong-v5")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--render", action="store_true", help="show the game in a window")
    p.add_argument("--gif", help="save the first game to this file")
    args = p.parse_args()

    net, frameskip = load_agent(args.model)
    mode = "human" if args.render else "rgb_array" if args.gif else None
    env = wrappers.make_env(args.env, mode, frameskip)
    rng = np.random.default_rng(args.seed)

    scores = []
    for game in range(args.games):
        frames = [] if args.gif and game == 0 else None
        scores.append(play_game(env, net, rng, args.seed + game, frames=frames))
        print(f"game {game + 1:>3}: {scores[-1]:+.0f}", flush=True)
        if frames:
            import imageio.v2 as imageio
            imageio.mimsave(args.gif, frames[::2], duration=66, loop=0)
    s = np.array(scores)
    print(f"mean {s.mean():+.1f}, std {s.std():.1f}, worst {s.min():+.0f}, "
          f"best {s.max():+.0f}, won {np.mean(s > 0):.0%} of {len(s)} games")
    env.close()


if __name__ == "__main__":
    main()
