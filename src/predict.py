import argparse

import torch
from PIL import Image
from torchvision import transforms

from src.grid import GridState
from src.constants import (
    CHECKPOINT_PATH,
    DEVICE,
    GRID_SIZE,
    NUM_STEPS,
    EMNIST_BALANCED_MAPPING_PATH
)
from src.metrics import collective_logits, consensus_fraction
from src.nca import NCA


def load_image(path: str, invert: bool) -> torch.Tensor:
    """Image file -> (1, 1, 28, 28) float tensor in [0, 1]."""
    image = Image.open(path).convert("L").resize((GRID_SIZE, GRID_SIZE), Image.BILINEAR)
    tensor = transforms.ToTensor()(image)  # (1, H, W)
    if invert:
        tensor = 1.0 - tensor
    return tensor.unsqueeze(0)


def load_model(checkpoint: str) -> NCA:
    model = NCA().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()
    return model


label_mappings = {}

with open(EMNIST_BALANCED_MAPPING_PATH, "r") as f:
    lines = f.readlines()
    for line in lines:
        line = line.strip()
        label, character = line.split(" ")
        label_mappings[int(label)] = character



@torch.no_grad()
def predict(model: NCA, image: torch.Tensor, steps: int, top_k: int, report_every: int) -> None:
    image = image.to(DEVICE)
    state0 = GridState.from_image(image)
    print(f"alive cells: {int(state0.alive.sum().item())} / {GRID_SIZE * GRID_SIZE}")

    print("\nCollective prediction over time:")
    for step, state in enumerate(model.rollout(state0, steps), start=1):
        if step % report_every == 0 or step == steps:
            probs = torch.softmax(collective_logits(state), dim=1)[0]
            conf, idx = probs.max(dim=0)
            consensus = consensus_fraction(state)[0].item()
            print(f"  step {step:4d}: '{idx}'  confidence {conf:.3f}  consensus {consensus:.3f}")

    probs = torch.softmax(collective_logits(state), dim=1)[0]
    top_probs, top_idx = probs.topk(top_k)
    print(f"\nFinal answer: {top_idx[0]} {chr(int(label_mappings[top_idx[0].item()]))}")
    print(f"Top {top_k}:")
    for p, i in zip(top_probs, top_idx):
        print(f"  '{i}'  {p:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Classify one image with a trained NCA.")
    parser.add_argument("--image", help="path to an image file")
    parser.add_argument("--checkpoint", default=CHECKPOINT_PATH, help="path to a .pt state dict")
    parser.add_argument("--steps", type=int, default=NUM_STEPS, help="number of NCA steps to run")
    parser.add_argument("--invert", action="store_true", help="invert intensities (dark ink on white paper)")
    parser.add_argument("--top", type=int, default=3, help="how many top classes to show")
    parser.add_argument("--report-every", type=int, default=8, help="print the prediction every N steps")
    parser.add_argument("--seed", type=int, default=None, help="seed for the stochastic cell firing")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model = load_model(args.checkpoint)
    image = load_image(args.image, args.invert)
    predict(model, image, args.steps, args.top, args.report_every)


if __name__ == "__main__":
    main()