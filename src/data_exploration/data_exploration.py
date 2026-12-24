import os
import random
import string
import json

import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt

from src.constants import EMNIST_BALANCED_MAPPING_PATH


transform = transforms.Compose(
    [
        transforms.ToTensor(),
    ]
)

assets_folder = os.path.join(".", "assets")
result_folder = os.path.join(".", "results")
results_stats_path = os.path.join(".", "results", "stats.json")

label_mappings = {}

with open(EMNIST_BALANCED_MAPPING_PATH, "r") as f:
    lines = f.readlines()
    for line in lines:
        line = line.strip()
        label, character = line.split(" ")
        label_mappings[int(label)] = character


def dataset_stats(dataset):
    class_stats = {}
    image_resolutions = {}

    for item in dataset:
        label = item[1]
        if label not in class_stats:
            class_stats[label] = 0
        class_stats[label] += 1

        image = item[0]
        resolution = str(image.shape[1:])  # Get the resolution (height, width)
        if resolution not in image_resolutions:
            image_resolutions[resolution] = 0
        image_resolutions[resolution] += 1

    return class_stats, image_resolutions

if __name__ == "__main__":
    train_dataset = datasets.EMNIST(
        root="./data", split="balanced", train=True, download=True, transform=transform
    )

    test_dataset = datasets.EMNIST(
        root="./data",
        split="balanced",
        train=False,
        download=True,
        transform=transform,
    )

    results_json = {}

    results_json["train_dataset_size"] = len(train_dataset)
    results_json["test_dataset_size"] = len(test_dataset)

    train_class_stats, train_image_resolutions = dataset_stats(train_dataset)
    test_class_stats, test_image_resolutions = dataset_stats(test_dataset)

    results_json["train_class_stats"] = train_class_stats
    results_json["test_class_stats"] = test_class_stats
    results_json["train_image_resolutions"] = train_image_resolutions
    results_json["test_image_resolutions"] = test_image_resolutions

    json.dump(results_json, open(results_stats_path, "w"), indent=4)

    len_labels = len(train_class_stats)
    plt.bar(list(train_class_stats.keys()), list(train_class_stats.values()),  label="Train")
    plt.savefig(os.path.join(result_folder, "train_class_distribution.png"))
    plt.close()

    plt.bar(list(test_class_stats.keys()), list(test_class_stats.values()),  label="Test")
    plt.savefig(os.path.join(result_folder, "test_class_distribution.png"))
    plt.close()
