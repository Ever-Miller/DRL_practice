"""Train a DQN agent on CartPole, then test it on new games.

    python cartpole.py            # a few minutes on a CPU
    python cartpole.py --render   # also watch one game at the end

A game gives 1 point per step the pole stays up, 500 at most.
"""
import argparse

import gymnasium as gym
import numpy as np
import torch

import dqn_model
from dqn import ReplayBuffer, choose_actions, dqn_loss, epsilon_at

GAMMA = 0.99
BATCH_SIZE = 128
LEARNING_RATE = 5e-4
REPLAY_SIZE = 50_000
REPLAY_START = 1_000
TARGET_SYNC_STEPS = 500
EPSILON_DECAY_STEPS = 10_000
EPSILON_FINAL = 0.05
EVAL_EVERY = 2_500


def evaluate(net, games, first_seed, render_mode=None):
    env = gym.make("CartPole-v1", render_mode=render_mode)
    scores = []
    for g in range(games):
        state, _ = env.reset(seed=first_seed + g)
        score, over = 0.0, False
        while not over:
            with torch.no_grad():
                action = int(net(torch.as_tensor(state).unsqueeze(0)).argmax(1).item())
            state, reward, terminated, truncated, _ = env.step(action)
            score += reward
            over = terminated or truncated
        scores.append(score)
    env.close()
    return np.array(scores)


def train(seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    envs = gym.make_vec("CartPole-v1", num_envs=1, vectorization_mode="sync")
    net, target_net = dqn_model.MLP(4, 2), dqn_model.MLP(4, 2)
    target_net.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    buffer = ReplayBuffer(REPLAY_SIZE, 1, (4,), np.float32)

    states, _ = envs.reset(seed=seed)
    best, best_weights = -1.0, None
    for step in range(1, steps + 1):
        eps = epsilon_at(step, EPSILON_DECAY_STEPS, EPSILON_FINAL)
        actions = choose_actions(net, states, eps, 2, rng, "cpu")
        next_states, rewards, terminated, truncated, _ = envs.step(actions)
        buffer.add(states, actions, rewards, terminated, truncated)
        states = next_states
        if len(buffer) >= REPLAY_START:
            loss = dqn_loss(buffer.sample(BATCH_SIZE, rng), net, target_net, GAMMA, "cpu")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if step % TARGET_SYNC_STEPS == 0:
            target_net.load_state_dict(net.state_dict())
        if step % EVAL_EVERY == 0:
            score = evaluate(net, 20, first_seed=1_000).mean()
            print(f"step {step:>6,}  eps {eps:.2f}  evaluation {score:6.1f}", flush=True)
            if score > best:
                best = score
                best_weights = {k: v.clone() for k, v in net.state_dict().items()}
            if best >= 500:
                break
    envs.close()
    net.load_state_dict(best_weights)
    return net


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()

    net = train(args.seed, args.steps)
    s = evaluate(net, 100, first_seed=10_000)
    print(f"100 new games: mean {s.mean():.1f}, worst {s.min():.0f}, best {s.max():.0f}")
    if args.render:
        evaluate(net, 1, first_seed=20_000, render_mode="human")


if __name__ == "__main__":
    main()
