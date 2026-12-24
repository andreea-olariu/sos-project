import argparse
import ast
import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

NUM_CLASSES = 47
CHANCE = 1 / NUM_CLASSES
UNIFORM_LOSS = float(np.log(NUM_CLASSES)) 


RE_HEADER = re.compile(r"device=(\S+)\s+parameters=([\d,]+)")
RE_EPOCH = re.compile(r"epoch (\d+)/(\d+)")
RE_BATCH = re.compile(r"batch\s+(\d+)\s+loss\s+([\d.]+)")
RE_TRAIN_LOSS = re.compile(r"train loss ([\d.]+)")
RE_ACC = re.compile(r"test accuracy by step:\s*(\{.*\})")
RE_CELL = re.compile(r"cell accuracy ([\d.]+)\s+consensus ([\d.]+)")


@dataclass
class EpochLog:
    number: int
    batch_losses: list[tuple[int, float]] = field(default_factory=list)
    train_loss: float | None = None
    accuracy_at_step: dict[int, float] = field(default_factory=dict)
    cell_accuracy: float | None = None
    consensus: float | None = None

    @property
    def evaluated(self) -> bool:
        return bool(self.accuracy_at_step) and self.cell_accuracy is not None

    @property
    def final_accuracy(self) -> float:
        return self.accuracy_at_step[max(self.accuracy_at_step)]


def parse_log(text: str) -> tuple[list[EpochLog], int | None]:
    epochs: list[EpochLog] = []
    n_params = None
    for raw in text.splitlines():
        line = raw.strip()
        if m := RE_HEADER.match(line):
            n_params = int(m.group(2).replace(",", ""))
        elif m := RE_EPOCH.match(line):
            epochs.append(EpochLog(number=int(m.group(1))))
        elif not epochs:
            continue
        elif m := RE_BATCH.match(line):
            epochs[-1].batch_losses.append((int(m.group(1)), float(m.group(2))))
        elif m := RE_TRAIN_LOSS.match(line):
            epochs[-1].train_loss = float(m.group(1))
        elif m := RE_ACC.match(line):
            epochs[-1].accuracy_at_step = {int(k): v for k, v in ast.literal_eval(m.group(1)).items()}
        elif m := RE_CELL.match(line):
            epochs[-1].cell_accuracy = float(m.group(1))
            epochs[-1].consensus = float(m.group(2))
    return epochs, n_params



def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (10, 5.6),
            "font.size": 15,
            "axes.titlesize": 18,
            "axes.labelsize": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def save(fig, out_dir: Path, name: str) -> None:
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {path}")


def batches_per_epoch(epochs: list[EpochLog]) -> int:
    ids = [b for e in epochs for b, _ in e.batch_losses]
    diffs = Counter(b2 - b1 for e in epochs for (b1, _), (b2, _) in zip(e.batch_losses, e.batch_losses[1:]))
    interval = diffs.most_common(1)[0][0] if diffs else 100
    return max(ids) + interval


def moving_average(values: list[float], window: int) -> np.ndarray:
    return np.convolve(values, np.ones(window) / window, mode="valid")



def plot_loss(epochs: list[EpochLog], out_dir: Path) -> None:
    bpe = batches_per_epoch(epochs)
    xs = [e.number - 1 + b / bpe for e in epochs for b, _ in e.batch_losses]
    ys = [l for e in epochs for _, l in e.batch_losses]
    window = min(7, len(ys))

    fig, ax = plt.subplots()
    ax.plot(xs, ys, color="tab:blue", alpha=0.3, lw=1.5, label="logged batch loss")
    ax.plot(xs[window - 1 :], moving_average(ys, window), color="tab:blue", lw=3, label=f"moving average ({window} points)")
    ax.axhline(UNIFORM_LOSS, color="gray", ls="--", lw=1.5)
    ax.text(xs[-1], UNIFORM_LOSS + 0.04, f"", ha="right", color="gray", fontsize=12)
    ax.set_xlabel("epoch")
    ax.set_ylabel("per-cell cross-entropy loss")
    ax.set_title("Training loss")
    ax.set_xticks(range(0, len(epochs) + 1))
    ax.legend(loc="center right")
    save(fig, out_dir, "1_training_loss.png")


def plot_accuracy_vs_step(epochs: list[EpochLog], out_dir: Path) -> None:
    done = [e for e in epochs if e.evaluated]
    colors = plt.cm.Blues(np.linspace(0.35, 0.95, len(done)))

    fig, ax = plt.subplots()
    for i, (e, color) in enumerate(zip(done, colors)):
        steps = sorted(e.accuracy_at_step)
        is_last = i == len(done) - 1
        ax.plot(
            steps,
            [e.accuracy_at_step[s] for s in steps],
            marker="o",
            color=color,
            lw=3.5 if is_last else 1.8,
            alpha=1.0 if is_last else 0.8,
            label=f"epoch {e.number}",
        )
    ax.axhline(CHANCE, color="gray", ls="--", lw=1.5)
    all_steps = sorted(done[0].accuracy_at_step)
    ax.text(all_steps[-1], CHANCE + 0.012, f"", color="gray", fontsize=12, ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_steps, [str(s) for s in all_steps])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("NCA step")
    ax.set_ylabel("collective test accuracy")
    ax.legend(ncol=2, loc="upper left")
    save(fig, out_dir, "2_accuracy_vs_step.png")


def plot_metrics_per_epoch(epochs: list[EpochLog], out_dir: Path) -> None:
    done = [e for e in epochs if e.evaluated]
    x = [e.number for e in done]
    fig, ax = plt.subplots()
    ax.plot(x, [e.final_accuracy for e in done], marker="o", lw=3, label="collective accuracy (vote of all cells)")
    ax.plot(x, [e.consensus for e in done], marker="s", lw=3, label="consensus (cells agreeing with vote)")
    ax.plot(x, [e.cell_accuracy for e in done], marker="^", lw=3, label="cell accuracy (cells individually right)")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xticks(x)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test metric at final step")
    ax.set_title("Metrics over training")
    ax.legend(loc="lower right", fontsize=12)
    save(fig, out_dir, "3_metrics_per_epoch.png")


def plot_final_bars(epoch: EpochLog, out_dir: Path) -> None:
    names = ["Collective\naccuracy", "Cell\nconsensus", "Cells individually\ncorrect"]
    values = [epoch.final_accuracy, epoch.consensus, epoch.cell_accuracy]
    fig, ax = plt.subplots()
    bars = ax.bar(names, values, color=["tab:blue", "tab:orange", "tab:green"], width=0.55)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.1%}", ha="center", fontsize=18)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 0.8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("share of test set / alive cells")
    save(fig, out_dir, "4_collective_vs_cells.png")



def write_summary(epochs: list[EpochLog], out_dir: Path) -> None:
    done = [e for e in epochs if e.evaluated]
    steps = sorted(done[0].accuracy_at_step)
    header = ["epoch", "train_loss"] + [f"acc@{s}" for s in steps] + ["cell_acc", "consensus"]
    rows = [
        [e.number, e.train_loss] + [e.accuracy_at_step[s] for s in steps] + [e.cell_accuracy, e.consensus]
        for e in done
    ]
    path = out_dir / "summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"saved {path}\n")

    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        cells = [str(row[0]), f"{row[1]:.3f}"] + [f"{v:.1%}" for v in row[2:]]
        print("| " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Make slide figures from baseline.py training logs.")
    parser.add_argument("log", help="text file with the training output")
    parser.add_argument("--out", default="figures", help="output directory")
    parser.add_argument("--epoch", type=int, default=None, help="epoch for the bar chart (default: last)")
    args = parser.parse_args()

    epochs, n_params = parse_log(Path(args.log).read_text(encoding="utf-8"))
    done = [e for e in epochs if e.evaluated]
    if not done:
        raise SystemExit("No evaluated epochs found in the log. Is this the baseline.py output?")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    chosen = done[-1] if args.epoch is None else next((e for e in done if e.number == args.epoch), None)
    if chosen is None:
        raise SystemExit(f"Epoch {args.epoch} not found. Available: {[e.number for e in done]}")

    if n_params:
        print(f"parameters: {n_params:,}")
    best = max(done, key=lambda e: e.final_accuracy)
    print(f"best epoch by final accuracy: {best.number} ({best.final_accuracy:.1%}); last: {done[-1].number} ({done[-1].final_accuracy:.1%})\n")

    plot_loss(epochs, out_dir)
    plot_accuracy_vs_step(epochs, out_dir)
    plot_metrics_per_epoch(epochs, out_dir)
    plot_final_bars(chosen, out_dir)
    write_summary(epochs, out_dir)


if __name__ == "__main__":
    main()