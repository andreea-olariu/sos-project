from dataclasses import dataclass

import torch
import torch.nn.functional as F


from src.constants import (
    ALIVE_DILATION,
    ALIVE_THRESHOLD,
    CLASS_END,
    IMAGE_END,
    NUM_CHANNELS,
)


def compute_alive_mask(
    image: torch.Tensor,
    threshold: float = ALIVE_THRESHOLD,
    dilation: int = ALIVE_DILATION,
) -> torch.Tensor:
    strokes = (image > threshold).float()
    return F.max_pool2d(strokes, kernel_size=2 * dilation + 1, stride=1, padding=dilation)


@dataclass
class GridState:
    grid: torch.Tensor
    alive: torch.Tensor

    @classmethod
    def from_image(cls, image: torch.Tensor) -> "GridState":
        # given an image (1 channel), complete with the other channels and compute the alive mask (if pixels are background or not)
        batch, _, height, width = image.shape
        rest = image.new_zeros(batch, NUM_CHANNELS - IMAGE_END, height, width)
        grid = torch.cat([image, rest], dim=1)
        return cls(grid=grid, alive=compute_alive_mask(image))

    @property
    def image(self) -> torch.Tensor:
        # only the image channel
        return self.grid[:, :IMAGE_END]

    @property
    def class_logits(self) -> torch.Tensor:
        # a channel for each class
        return self.grid[:, IMAGE_END:CLASS_END]

    @property
    def hidden(self) -> torch.Tensor:
        # the other channel for storing information and sharing with the others
        return self.grid[:, CLASS_END:]

    def updated(self, delta: torch.Tensor, fire: torch.Tensor) -> "GridState":
        new_grid = self.grid + delta * fire
        # image stays the same, update logits for each class + hidden channels 
        rest = new_grid[:, IMAGE_END:] * self.alive
        return GridState(grid=torch.cat([self.image, rest], dim=1), alive=self.alive)
