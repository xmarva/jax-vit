"""Train a ViT on CIFAR-10: ``python -m jax_vit.train --help``."""

import argparse
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import jax
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx

from jax_vit import data
from jax_vit.model import ViT, ViTConfig, count_params

EVAL_BATCH_SIZE = 500  # divides both 5,000 and 10,000, so the evaluation step compiles once


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 180
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    val_size: int = 5000
    seed: int = 42
    data_dir: str = "data"
    run_dir: str = "runs/vit-cifar10"


def make_optimizer(model: ViT, config: TrainConfig, steps_per_epoch: int) -> nnx.Optimizer:
    schedule = optax.cosine_decay_schedule(config.lr, config.epochs * steps_per_epoch)
    tx = optax.adamw(schedule, weight_decay=config.weight_decay)
    return nnx.Optimizer(model, tx, wrt=nnx.Param)


def loss_fn(model: ViT, images: jax.Array, labels: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Mean cross-entropy, and the number of correct predictions."""
    logits = model(images)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
    return loss, (logits.argmax(-1) == labels).sum()


def update(model: ViT, optimizer: nnx.Optimizer, images: jax.Array, labels: jax.Array):
    """One gradient step on images that are ready for the model."""
    (loss, correct), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, images, labels)
    optimizer.update(model, grads)
    return loss, correct


@nnx.jit
def train_step(model: ViT, optimizer: nnx.Optimizer, batch: data.Split, key: jax.Array):
    # Augmentation lives inside the compiled step: the host only ships uint8 pixels.
    key = jax.random.fold_in(key, optimizer.step[...])
    images = data.normalize(data.augment(key, batch.images))
    return update(model, optimizer, images, batch.labels)


@nnx.jit
def eval_step(model: ViT, batch: data.Split):
    return loss_fn(model, data.normalize(batch.images), batch.labels)


@nnx.jit
def predict(model: ViT, images: jax.Array) -> jax.Array:
    """Class probabilities for uint8 images."""
    return jax.nn.softmax(model(data.normalize(images)))


def evaluate(model: ViT, split: data.Split) -> dict[str, float]:
    """Loss and accuracy over a whole split, with dropout off."""
    model = nnx.view(model, deterministic=True)
    loss = correct = 0.0
    for start in range(0, len(split), EVAL_BATCH_SIZE):
        batch = split[start : start + EVAL_BATCH_SIZE]
        batch_loss, batch_correct = eval_step(model, batch)
        loss += batch_loss * len(batch)
        correct += batch_correct
    return {"loss": float(loss) / len(split), "acc": float(correct) / len(split)}


def save_params(run_dir: Path, model: ViT) -> None:
    with ocp.StandardCheckpointer() as checkpointer:
        checkpointer.save(run_dir.absolute() / "best", nnx.state(model, nnx.Param), force=True)


def load_model(run_dir: str | Path) -> ViT:
    """Rebuild the best model of a run from its config and checkpoint."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    model = ViT(ViTConfig(**config["model"]), rngs=nnx.Rngs(0))
    with ocp.StandardCheckpointer() as checkpointer:
        path = run_dir.absolute() / "best"
        nnx.update(model, checkpointer.restore(path, nnx.state(model, nnx.Param)))
    return model


def train(model_config: ViTConfig, config: TrainConfig) -> dict[str, float]:
    """Train, keep the weights with the best validation accuracy, and test those."""
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"model": asdict(model_config), "train": asdict(config)}
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2))
    log = run_dir / "metrics.jsonl"
    log.unlink(missing_ok=True)

    train_split, val_split, test_split = data.load_cifar10(
        config.data_dir, config.val_size, config.seed
    )
    steps_per_epoch = len(train_split) // config.batch_size
    model = ViT(model_config, rngs=nnx.Rngs(config.seed))
    optimizer = make_optimizer(model, config, steps_per_epoch)
    augment_key = jax.random.key(config.seed)
    shuffle_rng = np.random.default_rng(config.seed)
    print(f"{count_params(model):,} parameters, {steps_per_epoch} steps per epoch, "
          f"running on {jax.devices()[0].device_kind}")  # fmt: skip

    best_acc = -1.0
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        steps = [
            train_step(model, optimizer, batch, augment_key)
            for batch in data.batches(train_split, config.batch_size, shuffle_rng)
        ]
        # Reading metrics once per epoch keeps the steps dispatching asynchronously.
        losses, correct = np.array(jax.device_get(steps)).T
        val = evaluate(model, val_split)
        row = {
            "epoch": epoch,
            "train_loss": float(losses.mean()),
            "train_acc": float(correct.mean()) / config.batch_size,
            "val_loss": val["loss"],
            "val_acc": val["acc"],
            "seconds": round(time.perf_counter() - start, 1),
        }
        with log.open("a") as file:
            file.write(json.dumps(row) + "\n")
        print("  ".join(f"{k} {v:.4f}" if "_" in k else f"{k} {v}" for k, v in row.items()))

        if val["acc"] > best_acc:
            best_acc = val["acc"]
            save_params(run_dir, model)

    test = evaluate(load_model(run_dir), test_split)
    (run_dir / "test.json").write_text(json.dumps(test, indent=2))
    print(f"best val_acc {best_acc:.4f}  test_loss {test['loss']:.4f}  test_acc {test['acc']:.4f}")
    return test


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Vision Transformer on CIFAR-10.")
    for config in (ViTConfig, TrainConfig):
        group = parser.add_argument_group(config.__name__)
        for field in fields(config):
            flag = "--" + field.name.replace("_", "-")
            group.add_argument(
                flag,
                type=field.type,
                default=field.default,
                metavar=field.type.__name__.upper(),
                help="default: %(default)s",
            )
    args = vars(parser.parse_args())
    model_config, train_config = (
        config(**{field.name: args[field.name] for field in fields(config)})
        for config in (ViTConfig, TrainConfig)
    )
    train(model_config, train_config)


if __name__ == "__main__":
    main()
