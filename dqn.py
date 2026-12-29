"""The parts of DQN shared by pong.py and cartpole.py."""
import numpy as np
import torch
import torch.nn as nn


def epsilon_at(step, decay_steps, final, start=1.0):
    """Exploration rate, falling in a straight line from start to final."""
    return max(final, start - (start - final) * step / decay_steps)


@torch.no_grad()
def choose_actions(net, states, epsilon, n_actions, rng, device):
    """Epsilon-greedy: each environment decides separately whether to explore."""
    greedy = net(torch.as_tensor(states, device=device)).argmax(1).cpu().numpy()
    explore = rng.random(len(states)) < epsilon
    return np.where(explore, rng.integers(n_actions, size=len(states)), greedy)


def dqn_loss(batch, net, target_net, gamma, device, double=False):
    states, actions, rewards, terminated, next_states = (
        torch.as_tensor(x, device=device) for x in batch)
    q = net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = target_net(next_states)
        if double:   # Double DQN: net picks the action, target_net scores it
            best = net(next_states).argmax(1, keepdim=True)
            next_value = next_q.gather(1, best).squeeze(1)
        else:
            next_value = next_q.max(1).values
        # No future reward after a real ending. A game cut off by a time limit
        # is not a real ending, so it is not counted in `terminated`.
        target = rewards + gamma * next_value * (1.0 - terminated)
    return nn.functional.smooth_l1_loss(q, target)


class ReplayBuffer:
    """Ring buffer for several environments running side by side.

    Only the newest frame of each state is stored, as it came from the
    environment. Stacks of `n_stack` frames are rebuilt when a batch is drawn,
    which takes about 1/8 of the memory of storing state and next state.

    It expects gymnasium's default "next step" autoreset: after a game ends,
    the next call to step() ignores the action and returns the first
    observation of a new game. That step is not a real move, so it is never
    drawn for training.
    """

    def __init__(self, capacity, n_envs, frame_shape, dtype, n_stack=1):
        self.size = capacity // n_envs
        self.n_envs, self.n_stack = n_envs, n_stack
        self.frames = np.zeros((self.size, n_envs, *frame_shape), dtype)
        self.actions = np.zeros((self.size, n_envs), np.int64)
        self.rewards = np.zeros((self.size, n_envs), np.float32)
        self.terminated = np.zeros((self.size, n_envs), np.float32)
        self.valid = np.zeros((self.size, n_envs), bool)
        self.game_start = np.zeros((self.size, n_envs), np.int64)
        self.t = 0                                 # vector steps stored so far
        self._start = np.zeros(n_envs, np.int64)   # first step of current game
        self._ended = np.zeros(n_envs, bool)       # did the last step end it?

    def __len__(self):
        return min(self.t, self.size) * self.n_envs

    def add(self, frames, actions, rewards, terminated, truncated):
        """frames: what the agent saw. The rest: what happened after acting."""
        i = self.t % self.size
        self.frames[i] = frames
        self.actions[i] = actions
        self.rewards[i] = rewards
        self.terminated[i] = terminated
        self.valid[i] = ~self._ended
        self.game_start[i] = self._start
        self._start = np.where(self._ended, self.t + 1, self._start)
        self._ended = terminated | truncated
        self.t += 1

    def _stack(self, t, env, start):
        # Before a game has n_stack frames, its first frame is repeated.
        steps = [np.maximum(t - k, start) for k in range(self.n_stack - 1, -1, -1)]
        if self.n_stack == 1:
            return self.frames[t % self.size, env]
        return np.stack([self.frames[s % self.size, env] for s in steps], axis=1)

    def sample(self, batch_size, rng):
        # Leave out the newest step (its next frame is not stored yet) and the
        # oldest few (their earlier frames have been overwritten).
        low = max(0, self.t - self.size + self.n_stack - 1)
        t = np.empty(0, np.int64)
        env = np.empty(0, np.int64)
        while len(t) < batch_size:
            new_t = rng.integers(low, self.t - 1, size=batch_size)
            new_env = rng.integers(self.n_envs, size=batch_size)
            ok = self.valid[new_t % self.size, new_env]
            t, env = np.append(t, new_t[ok]), np.append(env, new_env[ok])
        t, env = t[:batch_size], env[:batch_size]
        i, start = t % self.size, self.game_start[t % self.size, env]
        return (self._stack(t, env, start), self.actions[i, env],
                self.rewards[i, env], self.terminated[i, env],
                self._stack(t + 1, env, start))
