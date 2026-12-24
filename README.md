# jax-vit

A Vision Transformer for CIFAR-10 in [JAX](https://docs.jax.dev) and
[Flax NNX](https://flax.readthedocs.io), ported from a
[PyTorch notebook](notebooks/vision-transformer-cifar.ipynb). Given the same weights, both
versions produce the same logits and follow the same training trajectory, and the
[tests](tests/test_parity.py) check that.

![Predictions on CIFAR-10 test images](assets/predictions.png)

## Quick start

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/xmarva/jax-vit && cd jax-vit
uv sync                 # CPU
uv sync --extra cuda    # or NVIDIA GPU (Linux)
```

Train the full model with the notebook's hyperparameters. Use a GPU for this. The first run downloads
CIFAR-10 (170 MB) to `data/`.

```bash
uv run python -m jax_vit.train
```

Or train a small one on a laptop CPU, at about a minute per epoch:

```bash
uv run python -m jax_vit.train --patch-size 8 --dim 128 --mlp-dim 256 --depth 3 --heads 4 \
    --dropout 0.1 --lr 1e-3 --epochs 8 --run-dir runs/small
```

Then get the test accuracy for each class, the learning curves and sample predictions:

```bash
uv run python -m jax_vit.evaluate runs/small
```

A run directory holds `config.json`, `metrics.jsonl`, `test.json` and the weights with the best
validation accuracy. `python -m jax_vit.train --help` lists every option.

To use a trained model from Python:

```python
from flax import nnx
from jax_vit.train import load_model, predict

model = nnx.view(load_model("runs/small"), deterministic=True)  # dropout off
probabilities = predict(model, images)  # uint8 images, (B, 32, 32, 3) -> (B, 10)
```

## Results

| Model | Parameters | Epochs | Val accuracy | Test accuracy |
|---|---:|---:|---:|---:|
| PyTorch notebook | 3,195,146 | 180 | 97.7% (leaked, see below) | 76.4% |
| JAX, small | 425,994 | 8 | 57.7% | **58.5%** |
| JAX, full size | 3,195,146 | 180 | not trained yet | not trained yet |

The small run took about 10 minutes on an Apple M2 CPU. It only shows that the pipeline learns on
real data: with a smaller model and far fewer epochs, it says nothing about how the two frameworks
compare.

![Learning curves of the small model](assets/curves.png)

**Why the notebook's validation accuracy is so high.** It calls `random_split` twice without
resetting the seed, once for the training set and once for the validation set. The two calls draw
different permutations, so 4,489 of the 5,000 validation images (90%) are also training images.
Here both sets come from a single permutation and never overlap. Compare against the notebook's
test accuracy, which is not affected.

## Model

```mermaid
flowchart LR
    A["Image<br/>32 × 32 × 3"] --> B["64 patches<br/>4 × 4 × 3"]
    B --> C["Linear<br/>to 256"]
    C --> D["Add [CLS] token and<br/>position embeddings"]
    D --> E["6 × encoder block"]
    E --> F["LayerNorm + Linear<br/>on [CLS]"]
    F --> G["10 logits"]
```

Each encoder block is pre-norm: `x + attention(norm(x))`, then `x + mlp(norm(x))`. Attention has
8 heads, the MLP has 512 hidden units, and dropout is 0.2. Training uses AdamW (learning rate
3e-4, weight decay 1e-4) with cosine decay, batches of 128, random flips and random resized crops.

## What the port keeps, and what it changes

Some Flax defaults differ from PyTorch's, and a naive port silently trains a different model.
This one matches PyTorch explicitly:

| | PyTorch | Flax default | Here |
|---|---|---|---|
| LayerNorm epsilon | 1e-5 | 1e-6 | 1e-5 |
| GELU | exact | tanh approximation | exact |
| Linear weights | U(±1/√fan_in) | LeCun normal | U(±1/√fan_in) |
| Attention dropout mask | one per sample and head | shared | one per sample and head |

These differences are deliberate:

- **Validation split** has no overlap with the training set.
- **Test accuracy** is measured on the weights with the best validation accuracy. The notebook
  tests the weights from the last epoch.
- **Cosine decay** advances every step instead of every epoch.
- **Augmentation** runs inside the compiled training step, on the device. Crops use fractional
  coordinates instead of whole pixels.
- **Biases** start at zero.
- **Logging** goes to a local `metrics.jsonl` instead of Weights & Biases.

## Code

| File | Contents |
|---|---|
| [`jax_vit/model.py`](jax_vit/model.py) | `ViTConfig`, `patchify`, `EncoderBlock`, `ViT` |
| [`jax_vit/data.py`](jax_vit/data.py) | CIFAR-10 download, split, batching, augmentation |
| [`jax_vit/train.py`](jax_vit/train.py) | Training loop, checkpoints, command line |
| [`jax_vit/evaluate.py`](jax_vit/evaluate.py) | Test accuracy by class, learning curves, sample predictions |
| [`tests/`](tests) | Parity with PyTorch, data, model and an end-to-end run |

`flax_model.py`, `pytorch_model.py`, `vit-pytorch.py` and `dataset.py` are early drafts from the
medical imaging version of this project. The package does not use them.

## Tests

```bash
uv run pytest
```

The parity tests copy the PyTorch weights into the Flax model, then compare the logits of the
full-size model and the losses over 10 AdamW steps. The losses agree to within 5e-6 relative error,
which is tight enough to catch a missing weight decay or an approximate GELU. The tests need no
dataset.

> [!NOTE]
> JAX is pinned below 0.12.2 because Flax 0.12.12 cannot import `flax.nnx` with that release.
