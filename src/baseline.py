import argparse
import json

import torch

from grid import GridState
from src.constants import (
    CHECKPOINT_PATH,
    DEVICE,
    EPOCHS,
    EVAL_STEPS,
    GRAD_CLIP_NORM,
    LEARNING_RATE,
    NUM_STEPS,
    RESULTS_PATH,
    SEED,
)
from src.data import get_loaders
from src.losses import nca_loss
from src.metrics import (
    cell_correct_fraction,
    collective_correct,
    consensus_fraction,
    count_parameters,
)
from src.nca import NCA


def train_epoch(model, loader, optimizer, max_batches=None) -> float:
    model.train()
    total_loss, n_batches = 0.0, 0

    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break

        images, labels = images.to(DEVICE), labels.to(DEVICE)

        final_state = model(GridState.from_image(images), NUM_STEPS)
        loss = nca_loss(final_state, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if i % 100 == 0:
            print(f"  batch {i:5d}  loss {loss.item():.4f}")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, max_batches=None) -> dict:
    model.eval()

    n_samples = 0

    correct_at_step = {s: 0 for s in EVAL_STEPS}

    cell_acc_sum, consensus_sum = 0.0, 0.0
    max_steps = max(EVAL_STEPS)

    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break

        images, labels = images.to(DEVICE), labels.to(DEVICE)
        n_samples += labels.size(0)

        for step, state in enumerate(model.rollout(GridState.from_image(images), max_steps), start=1):
            if step in correct_at_step:
                correct_at_step[step] += collective_correct(state, labels).item()
                
        cell_acc_sum += cell_correct_fraction(state, labels).sum().item()
        consensus_sum += consensus_fraction(state).sum().item()

    return {
        "accuracy_at_step": {s: correct_at_step[s] / n_samples for s in EVAL_STEPS},
        "cell_accuracy_final": cell_acc_sum / n_samples,
        "consensus_final": consensus_sum / n_samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-batches", type=int, default=None, help="limit batches per epoch (smoke test)")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    train_loader, test_loader = get_loaders()

    model = NCA().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    n_params = count_parameters(model)
    print(f"device={DEVICE}  parameters={n_params:,}")

    for epoch in range(1, args.epochs + 1):
        print(f"epoch {epoch}/{args.epochs}")
        train_loss = train_epoch(model, train_loader, optimizer, args.max_batches)
        results = evaluate(model, test_loader, args.max_batches)
        print(f"  train loss {train_loss:.4f}")
        print(f"  test accuracy by step: {results['accuracy_at_step']}")
        print(f"  cell accuracy {results['cell_accuracy_final']:.3f}  consensus {results['consensus_final']:.3f}")

    torch.save(model.state_dict(), CHECKPOINT_PATH)
    results["parameters"] = n_params
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {CHECKPOINT_PATH} and {RESULTS_PATH}")


if __name__ == "__main__":
    main()