import wrappers
import dqn_model

import argparse
import time
import numpy as np
import collections

import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import ale_py

from tensorboardX import SummaryWriter


DEFAULT_ENV_NAME = "ALE/Pong-v5"
MEAN_REWARD_BOUND = 19.0

GAMMA = 0.99
BATCH_SIZE = 16
REPLAY_SIZE = 10000
REPLAY_START_SIZE = 10000
LEARNING_RATE = 1e-4
SYNC_TARGET_FRAMES = 1000

EPSILON_DECAY_LAST_FRAME = 150000
EPSILON_START = 1.0
EPSILON_FINAL = 0.01

Experience = collections.namedtuple('Experience', field_names=['state', 'action', 'reward', 'done', 'new_state'])

class ExperienceBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)
    
    def __len__(self):
        return len(self.buffer)
    
    def append(self, experience):
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, dones, next_states = zip(*[self.buffer[idx] for idx in indices])
        return np.array(states), np.array(actions), np.array(rewards, dtype=np.float32), np.array(dones, dtype=np.uint8), np.array(next_states)
    

class Agent:
    def __init__(self, env, exp_buffer):
        self.env = env
        self.exp_buffer = exp_buffer
        self._reset()
    
    def _reset(self):
        self.state, _ = self.env.reset()
        self.total_reward = 0.0

    @torch.no_grad()
    def play_step(self, net, epsilon=0.0, device='cpu'):
        done_reward = None

        if np.random.random() < epsilon:
            action = self.env.action_space.sample()
        else:
            state_a = np.array([self.state], copy=False)
            state_v = torch.tensor(state_a).to(device)
            q_vals_v = net(state_v)
            _, act_v = torch.max(q_vals_v, dim=1)
            action = int(act_v.item())
        
        new_state, reward, is_done, trunc, info = self.env.step(action)
        self.total_reward += reward

        exp = Experience(self.state, action, reward, is_done, new_state)
        self.exp_buffer.append(exp)
        self.state = new_state
        if is_done:
            done_reward = self.total_reward
            self._reset()
        return done_reward
    

def calc_loss(batch, net, tgt_net, device="cpu"):
    states, actions, rewards, dones, next_states = batch 
    states_v = torch.tensor(np.array(states, copy=False)).to(device)
    next_states_v = torch.tensor(np.array(next_states, copy=False)).to(device)
    actions_v = torch.tensor(actions).to(device)
    rewards_v = torch.tensor(rewards).to(device)
    done_mask = torch.BoolTensor(dones).to(device)
    state_action_values = net(states_v).gather(1, actions_v.unsqueeze(-1)).squeeze(-1)
    next_state_values = tgt_net(next_states_v).max(1)[0]
    next_state_values[done_mask] = 0.0
    next_state_values = next_state_values.detach()
    expected_state_action_values = (next_state_values * GAMMA) + rewards_v
    return nn.MSELoss() (state_action_values, expected_state_action_values)


from gymnasium.vector import AsyncVectorEnv

def make_env_fn(env_name):
    return lambda: wrappers.make_env(env_name, render_mode=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="Enable cuda")
    parser.add_argument("--env", default=DEFAULT_ENV_NAME,
                        help="Name of the environment")
    parser.add_argument("--num_envs", type=int, default=8,
                        help="Number of parallel envs")
    args = parser.parse_args()

    device = torch.device("cuda" if args.cuda else "cpu")
    safe_env = args.env.replace("/", "_")

    # 1) Create N vectorized envs
    num_envs = args.num_envs
    env_fns = [ make_env_fn(args.env) for _ in range(num_envs) ]
    envs = AsyncVectorEnv(env_fns)

    # 2) Build networks & optimizer
    obs_shape = envs.single_observation_space.shape
    n_actions = envs.single_action_space.n
    net     = dqn_model.DQN(obs_shape, n_actions).to(device)
    tgt_net = dqn_model.DQN(obs_shape, n_actions).to(device)
    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)

    writer = SummaryWriter(comment="-" + safe_env)
    print(net)

    # 3) Replay buffer and state init
    buffer = ExperienceBuffer(REPLAY_SIZE)
    states, _ = envs.reset()  # shape: (num_envs, *obs_shape)
    total_rewards = np.zeros(num_envs, dtype=np.float32)

    epsilon = EPSILON_START
    frame_idx = 0
    ts_frame = 0
    ts = time.time()
    best_m_reward = None

    # Logging grouping
    LOG_EVERY = 100
    window_completions = []

    while True:
        frame_idx += 1

        # 4) Decay epsilon
        epsilon = max(EPSILON_FINAL,
                      EPSILON_START - frame_idx / EPSILON_DECAY_LAST_FRAME)

        # 5) Batch action selection
        states_v = torch.tensor(states, dtype=torch.float32, device=device)
        with torch.no_grad():
            q_vals = net(states_v)  # [N, n_actions]
            best_actions = q_vals.argmax(dim=1).cpu().numpy()

        rnd = np.random.random(size=num_envs)
        actions = np.where(rnd < epsilon,
                           envs.single_action_space.sample(),
                           best_actions)

        # 6) Step all envs
        next_states, rewards, dones, truncs, infos = envs.step(actions)

        # 7) Store transitions & accumulate rewards
        for idx in range(num_envs):
            buffer.append(Experience(
                state=states[idx],
                action=actions[idx],
                reward=rewards[idx],
                done=(dones[idx] or truncs[idx]),
                new_state=next_states[idx]
            ))
            total_rewards[idx] += rewards[idx]

        states = next_states

        # 8) Track completions for grouping
        for idx, done_flag in enumerate(dones | truncs):
            if done_flag:
                window_completions.append(total_rewards[idx])
                total_rewards[idx] = 0.0

        # 9) Periodic grouped logging
        if frame_idx % LOG_EVERY == 0 and window_completions:
            count = len(window_completions)
            mean_r = np.mean(window_completions)
            speed = (frame_idx - ts_frame) / (time.time() - ts)
            ts_frame = frame_idx
            ts = time.time()

            print(f"{frame_idx:>6}: in last {LOG_EVERY} frames finished {count} games,"
                  f" avg reward {mean_r:>6.3f}, eps {epsilon:.2f}, speed {speed:>6.2f} f/s")

            # TensorBoard logging
            writer.add_scalar("epsilon", epsilon, frame_idx)
            writer.add_scalar("speed", speed, frame_idx)
            writer.add_scalar("reward_grouped", mean_r, frame_idx)

            # Checkpoint best
            if best_m_reward is None or best_m_reward < mean_r:
                fname = f"{safe_env}-best_{mean_r:.0f}.dat"
                torch.save(net.state_dict(), fname)
                best_m_reward = mean_r
                print(f"Saved new best model: {fname}")

            window_completions.clear()

        # 10) Warm‑up replay buffer
        if len(buffer) < REPLAY_START_SIZE:
            continue

        # 11) Sync target network
        if frame_idx % SYNC_TARGET_FRAMES == 0:
            tgt_net.load_state_dict(net.state_dict())

        # 12) Training step
        batch = buffer.sample(BATCH_SIZE)
        loss_t = calc_loss(batch, net, tgt_net, device=device)
        optimizer.zero_grad()
        loss_t.backward()
        optimizer.step()
