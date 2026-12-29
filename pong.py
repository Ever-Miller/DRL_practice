"""Train a DQN agent on Pong from pixels.

    python pong.py            # uses a GPU if there is one
    python pong.py --double   # Double DQN targets

One "step" below is one decision in one game (4 emulator frames).
"""
import argparse
import csv
import time

import gymnasium as gym
import numpy as np
import torch

import dqn_model
import wrappers
from dqn import ReplayBuffer, choose_actions, dqn_loss, epsilon_at
from test_pong import play_game

GAMMA = 0.99
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
REPLAY_SIZE = 100_000
REPLAY_START = 10_000
STEPS_PER_UPDATE = 4          # one gradient step for every 4 decisions
TARGET_SYNC_UPDATES = 1_000   # gradient steps between target network copies
EPSILON_DECAY_STEPS = 200_000
EPSILON_FINAL = 0.01
EVAL_EVERY = 50_000
EVAL_GAMES = 10


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="ALE/Pong-v5")
    p.add_argument("--steps", type=int, default=4_000_000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--double", action="store_true", help="use Double DQN targets")
    p.add_argument("--bf16", action="store_true",
                   help="16-bit convolutions, faster on recent CPUs and GPUs")
    p.add_argument("--stop-at", type=float, default=19.5,
                   help="stop when an evaluation averages this score")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="pong_dqn.pt")
    p.add_argument("--log", default="pong_training.csv")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    n = args.num_envs

    envs = gym.vector.AsyncVectorEnv(
        [lambda: wrappers.make_env(args.env) for _ in range(n)])
    eval_env = wrappers.make_env(args.env)
    n_actions = envs.single_action_space.n
    net = dqn_model.DQN(envs.single_observation_space.shape, n_actions).to(device)
    target_net = dqn_model.DQN(envs.single_observation_space.shape, n_actions).to(device)
    target_net.load_state_dict(net.state_dict())
    net.fast_conv = target_net.fast_conv = args.bf16
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    buffer = ReplayBuffer(REPLAY_SIZE, n, (84, 84), np.uint8, n_stack=4)

    log = open(args.log, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "epsilon", "train_score_last_20", "eval_score", "loss", "minutes"])

    states, _ = envs.reset(seed=args.seed)
    running, finished, losses = np.zeros(n), [], []
    best, updates, t0 = -np.inf, 0, time.time()

    for step in range(n, args.steps + 1, n):
        eps = epsilon_at(step, EPSILON_DECAY_STEPS, EPSILON_FINAL)
        actions = choose_actions(net, states, eps, n_actions, rng, device)
        next_states, rewards, terminated, truncated, _ = envs.step(actions)
        buffer.add(states[:, -1], actions, rewards, terminated, truncated)
        states = next_states

        running += rewards
        for i in np.flatnonzero(terminated | truncated):
            finished.append(running[i])
            running[i] = 0.0

        if len(buffer) >= REPLAY_START:
            while updates * STEPS_PER_UPDATE < step - REPLAY_START:
                loss = dqn_loss(buffer.sample(BATCH_SIZE, rng), net, target_net,
                                GAMMA, device, args.double)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                updates += 1
                if updates % TARGET_SYNC_UPDATES == 0:
                    target_net.load_state_dict(net.state_dict())

        if step % EVAL_EVERY < n:
            # Judge the agent on separate games with fixed seeds, not on
            # whichever training games happened to finish recently.
            score = np.mean([play_game(eval_env, net, rng, seed=1_000 + g, device=device)
                             for g in range(EVAL_GAMES)])
            recent = np.mean(finished[-20:]) if finished else float("nan")
            minutes = (time.time() - t0) / 60
            mean_loss = np.mean(losses) if losses else float("nan")
            writer.writerow([step, f"{eps:.3f}", f"{recent:.2f}", f"{score:.2f}",
                             f"{mean_loss:.5f}", f"{minutes:.1f}"])
            log.flush()
            losses.clear()
            print(f"step {step:>8,}  eps {eps:.2f}  training games {recent:+6.1f}  "
                  f"evaluation {score:+6.1f}  {minutes:5.1f} min", flush=True)
            if score > best:
                best = score
                torch.save({"model": {k: v.cpu() for k, v in net.state_dict().items()},
                            "env_frameskip": 1, "step": step, "eval_score": float(score)},
                           args.out)
            if score >= args.stop_at:
                break
    print(f"best evaluation {best:+.1f}, saved to {args.out}")
    envs.close()
    eval_env.close()


if __name__ == "__main__":
    main()
