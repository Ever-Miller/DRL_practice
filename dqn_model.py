import torch
import torch.nn as nn


class DQN(nn.Module):
    """Convolutional Q-network for stacks of 84x84 game frames.

    Takes a batch of uint8 frames and returns one Q-value per action. Pixels
    are scaled to 0..1 here, so frames can be stored as bytes everywhere else.
    """

    def __init__(self, input_shape, n_actions, hidden=512):
        super().__init__()
        self.fast_conv = False   # 16-bit convolutions, set by pong.py --bf16
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
        )
        with torch.no_grad():
            conv_out = self.conv(torch.zeros(1, *input_shape)).numel()
        self.fc = nn.Sequential(
            nn.Linear(conv_out, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        x = x.float() / 255.0
        # Only the convolutions run in 16 bits. The Q-values stay in 32, since
        # the differences between actions in Pong are small.
        with torch.autocast(x.device.type, torch.bfloat16, enabled=self.fast_conv):
            x = self.conv(x)
        return self.fc(x.float().flatten(1))


class MLP(nn.Module):
    """Small fully connected Q-network for vector states such as CartPole."""

    def __init__(self, n_inputs, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x.float())
