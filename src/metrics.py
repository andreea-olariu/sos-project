import torch
import torch.nn as nn

from src.grid import GridState


def collective_logits(state: GridState) -> torch.Tensor:
    alive = state.alive
    return (state.class_logits * alive).sum(dim=(2, 3)) / alive.sum(dim=(2, 3)).clamp(min=1)


def collective_prediction(state: GridState) -> torch.Tensor:
    return collective_logits(state).argmax(dim=1)


def collective_correct(state: GridState, labels: torch.Tensor) -> torch.Tensor:
    return (collective_prediction(state) == labels).sum()


def cell_correct_fraction(state: GridState, labels: torch.Tensor) -> torch.Tensor:
    cell_pred = state.class_logits.argmax(dim=1)  # (B, H, W)
    hits = (cell_pred == labels[:, None, None]).float() * state.alive[:, 0]
    return hits.sum(dim=(1, 2)) / state.alive[:, 0].sum(dim=(1, 2)).clamp(min=1)


def consensus_fraction(state: GridState) -> torch.Tensor:
    cell_pred = state.class_logits.argmax(dim=1)
    agree = (cell_pred == collective_prediction(state)[:, None, None]).float() * state.alive[:, 0]
    return agree.sum(dim=(1, 2)) / state.alive[:, 0].sum(dim=(1, 2)).clamp(min=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)