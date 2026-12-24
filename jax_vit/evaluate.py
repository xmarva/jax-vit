"""Evaluate and plot a finished run: ``python -m jax_vit.evaluate runs/vit-cifar10``."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from flax import nnx

from jax_vit import data
from jax_vit.model import ViT
from jax_vit.train import evaluate, load_model, predict

TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def predict_labels(model: ViT, split: data.Split, batch_size: int = 500) -> np.ndarray:
    model = nnx.view(model, deterministic=True)
    starts = range(0, len(split), batch_size)
    return np.concatenate(
        [predict(model, split.images[i : i + batch_size]).argmax(-1) for i in starts]
    )


def plot_curves(metrics: list[dict], path: Path) -> None:
    """Loss and accuracy by epoch, for the training and validation splits."""
    epochs = [row["epoch"] for row in metrics]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for axis, metric, title in zip(axes, ("loss", "acc"), ("Cross-entropy loss", "Accuracy")):
        for split, color in (("train", TRAIN_COLOR), ("val", VAL_COLOR)):
            values = [row[f"{split}_{metric}"] for row in metrics]
            axis.plot(epochs, values, color=color, linewidth=2, label=split)
        axis.set_title(title, loc="left", color=INK)
        axis.set_xlabel("Epoch", color=MUTED)
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.yaxis.get_major_locator().set_params(steps=[1, 2, 5, 10])
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        axis.spines[:].set_visible(False)
    axes[1].yaxis.set_major_formatter("{x:.0%}")
    axes[0].legend(frameon=False, labelcolor=INK)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_predictions(split: data.Split, predicted: np.ndarray, path: Path) -> None:
    """The first images of a split with their predicted labels, and the true ones if wrong."""
    figure, axes = plt.subplots(2, 8, figsize=(12, 3.8), layout="constrained")
    for axis, image, label, guess in zip(axes.flat, split.images, split.labels, predicted):
        axis.imshow(image)
        axis.axis("off")
        correct = label == guess
        title = f"✓ {data.CLASSES[guess]}"
        if not correct:
            title = f"✗ {data.CLASSES[guess]}\n({data.CLASSES[label]})"
        axis.set_title(title, fontsize=10, color=INK, fontweight="normal" if correct else "bold")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and plot a finished run.")
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args().run_dir

    config = json.loads((run_dir / "config.json").read_text())["train"]
    _, _, test = data.load_cifar10(config["data_dir"], config["val_size"], config["seed"])
    model = load_model(run_dir)
    result = evaluate(model, test)
    predicted = predict_labels(model, test)

    print(f"test_loss {result['loss']:.4f}  test_acc {result['acc']:.4f}\n")
    for index, name in enumerate(data.CLASSES):
        print(f"{name:<12}{(predicted[test.labels == index] == index).mean():.1%}")

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    plot_curves(metrics, run_dir / "curves.png")
    plot_predictions(test, predicted, run_dir / "predictions.png")
    print(f"\nSaved curves.png and predictions.png to {run_dir}")


if __name__ == "__main__":
    main()
