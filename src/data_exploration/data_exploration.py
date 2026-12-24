import os
import random
import string

import torchvision
import torchvision.transforms as transforms
import torch

import matplotlib.pyplot as plt

transform = transforms.Compose(
    [
        transforms.ToTensor(),
    ]
)

assets_folder = os.path.join(os.path.dirname(__file__), "assets")
label_mappings = {}

with open("emnist-balanced-mapping.txt", "r") as f:
    lines = f.readlines()
    for line in lines:
        line = line.strip()
        label, character = line.split(" ")
        label_mappings[int(label)] = character


if __name__ == "__main__":
    train_dataset = torchvision.datasets.EMNIST(
        root="./data", split="balanced", train=True, download=True, transform=transform
    )

    test_dataset = torchvision.datasets.EMNIST(
        root="./data",
        split="balanced",
        train=False,
        download=True,
        transform=transform,
    )

    print(len(train_dataset))
    class_stats = {}
    for i in range(10):
        image, label = train_dataset[i]
        actual_label = chr(int(label_mappings[label]))
        # print(f"Image shape: {image.shape}, Label: {actual_label}")

        if actual_label not in class_stats:
            class_stats[actual_label] = 0

        image = torch.rot90(image, k=1, dims=(-1, -2)) 
        image = torch.flip(image, dims=(-1,))         

        fig, ax = plt.subplots()
        ax.imshow(image.squeeze(), cmap="gray")

        ticks = [i - 0.5 for i in range(29)]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.grid(color="red", linewidth=0.4)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

        if actual_label == "Q":
            for row in range(28):
                for col in range(28):
                    letter = random.choice(string.ascii_letters)
                    ax.text(col, row, 'Q', ha="center", va="center",
                            fontsize=5, color="blue")

        fig.savefig(os.path.join(assets_folder, f"image_{i}.png"))
        plt.close(fig)