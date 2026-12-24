import torch
import torch.nn.functional as F

from src.grid import GridState


def nca_loss(state: GridState, labels: torch.Tensor) -> torch.Tensor:
    logits = state.class_logits  # (B, K, H, W)
    batch, _, height, width = logits.shape

    target = labels[:, None, None].expand(batch, height, width)

    per_cell = F.cross_entropy(logits, target, reduction="none")  # (B, H, W)

    alive = state.alive[:, 0]
    return (per_cell * alive).sum() / alive.sum().clamp(min=1)