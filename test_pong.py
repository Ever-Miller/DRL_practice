import torch
import numpy as np
import gymnasium as gym
import ale_py
import dqn_model
import wrappers
import cv2

class Agent:
    def __init__(self, env):
        self.state = None
        self.env = env
        self._reset()
    
    def _reset(self):
        self.state, _ = self.env.reset()
        self.total_reward = 0.0

    @torch.no_grad()
    def play_step(self, net, device='cpu'):
        done_reward = None

        state_a = np.asarray([self.state])
        state_v = torch.tensor(state_a).to(device)
        q_vals_v = net(state_v)
        _, act_v = torch.max(q_vals_v, dim=1)
        action = int(act_v.item())
        
        new_state, reward, is_done, trunc, info = self.env.step(action)
        self.total_reward += reward

        self.state = new_state
        if is_done:
            done_reward = self.total_reward
            self._reset()
        return done_reward

env = wrappers.make_env("ALE/Pong-v5", render_mode="human")
Q = dqn_model.DQN(env.observation_space.shape,
                        env.action_space.n)
state_dict = torch.load("C:/Users/3verj/OneDrive/Desktop/RL Books/Hands on DRL/ALE_Pong-v5-best_20.dat", weights_only=True)
Q.load_state_dict(state_dict)
A = Agent(env)

while True:
    total_r = A.play_step(Q)
    if total_r:
        break
print(f"Total reward: {total_r}")