from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.grid import GridState
from src.constants import FIRE_RATE, NUM_CHANNELS, UPDATE_HIDDEN_WIDTH


def _perception_filters(num_channels: int) -> torch.Tensor:
    # data from self + neighbours
    identity = torch.tensor(
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8
    sobel_y = sobel_x.T

    filters = torch.stack([identity, sobel_x, sobel_y])[:, None]

    return filters.repeat(num_channels, 1, 1, 1)


class NCA(nn.Module):
    def __init__(
        self,
        num_channels: int = NUM_CHANNELS,
        update_width: int = UPDATE_HIDDEN_WIDTH,
        fire_rate: float = FIRE_RATE,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.fire_rate = fire_rate

        # not trainable
        self.register_buffer("filters", _perception_filters(num_channels))

        self.fc1 = nn.Conv2d(3 * num_channels, update_width, kernel_size=1)
        self.fc2 = nn.Conv2d(update_width, num_channels,
                             kernel_size=1, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def perceive(self, grid: torch.Tensor) -> torch.Tensor:
        return F.conv2d(grid, self.filters, padding=1, groups=self.num_channels)

    def step(self, state: GridState) -> GridState:
        delta = self.fc2(F.relu(self.fc1(self.perceive(state.grid))))
        batch, _, height, width = state.grid.shape
        fire = (torch.rand(batch, 1, height, width,
                device=state.grid.device) < self.fire_rate).float()
        return state.updated(delta, fire)

    def rollout(self, state: GridState, steps: int) -> Iterator[GridState]:
        for _ in range(steps):
            state = self.step(state)
            yield state

    def forward(self, state: GridState, steps: int) -> GridState:
        for state in self.rollout(state, steps):
            pass
        return state
