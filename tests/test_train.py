import json
import sys

import matplotlib
import numpy as np

from jax_vit import data
from jax_vit import evaluate as evaluation
from jax_vit.model import ViTConfig
from jax_vit.train import TrainConfig, evaluate, load_model, train


def test_a_full_run_learns_and_can_be_evaluated(fake_cifar10, tmp_path, monkeypatch, capsys):
    model_config = ViTConfig(patch_size=8, dim=32, mlp_dim=64, depth=1, heads=2, dropout=0.1)
    config = TrainConfig(
        epochs=8, batch_size=20, lr=3e-3, val_size=100,
        data_dir=str(fake_cifar10), run_dir=str(tmp_path / "run"),
    )  # fmt: skip
    test = train(model_config, config)
    assert test["acc"] > 0.5  # chance is 0.1

    metrics = [json.loads(line) for line in (tmp_path / "run/metrics.jsonl").open()]
    assert [row["epoch"] for row in metrics] == list(range(1, 9))

    _, val, _ = data.load_cifar10(fake_cifar10, config.val_size, config.seed)
    restored = evaluate(load_model(tmp_path / "run"), val)
    assert np.isclose(restored["acc"], max(row["val_acc"] for row in metrics))

    monkeypatch.setattr(sys, "argv", ["evaluate", str(tmp_path / "run")])
    matplotlib.use("Agg")
    evaluation.main()
    assert f"test_acc {test['acc']:.4f}" in capsys.readouterr().out
    assert (tmp_path / "run/curves.png").exists() and (tmp_path / "run/predictions.png").exists()
