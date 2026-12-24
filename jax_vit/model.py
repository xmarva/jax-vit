"""Vision Transformer in Flax NNX.

A port of the PyTorch model in ``notebooks/vision-transformer-cifar.ipynb``. Given the
same weights the two produce the same logits; ``tests/test_parity.py`` checks it.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from flax import nnx

# PyTorch's default initialisers, so that both models start from the same distributions.
linear_init = nnx.initializers.variance_scaling(1 / 3, "fan_in", "uniform")  # nn.Linear
qkv_init = nnx.initializers.variance_scaling(1 / 2, "fan_in", "uniform")  # nn.MultiheadAttention
token_init = nnx.initializers.normal(stddev=1.0)  # torch.randn

# PyTorch's defaults again: Flax would use epsilon=1e-6 and the tanh approximation of GELU.
LayerNorm = partial(nnx.LayerNorm, epsilon=1e-5)
Linear = partial(nnx.Linear, kernel_init=linear_init)
gelu = partial(jax.nn.gelu, approximate=False)


@dataclass(frozen=True)
class ViTConfig:
    image_size: int = 32
    patch_size: int = 4
    channels: int = 3
    num_classes: int = 10
    dim: int = 256
    mlp_dim: int = 512
    depth: int = 6
    heads: int = 8
    dropout: float = 0.2

    def __post_init__(self):
        if self.image_size % self.patch_size:
            raise ValueError(
                f"image_size={self.image_size} is not divisible by patch_size={self.patch_size}"
            )
        if self.dim % self.heads:
            raise ValueError(f"dim={self.dim} is not divisible by heads={self.heads}")

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


def patchify(images: jax.Array, patch_size: int) -> jax.Array:
    """Cut images into flat patches, row by row: (B, H, W, C) -> (B, N, P * P * C)."""
    b, h, w, c = images.shape
    p = patch_size
    x = images.reshape(b, h // p, p, w // p, p, c)
    return x.swapaxes(2, 3).reshape(b, -1, p * p * c)


class EncoderBlock(nnx.Module):
    """Pre-norm transformer block: attention, then an MLP, each with a residual connection."""

    def __init__(self, config: ViTConfig, *, rngs: nnx.Rngs):
        self.attention_norm = LayerNorm(config.dim, rngs=rngs)
        self.attention = nnx.MultiHeadAttention(
            config.heads,
            config.dim,
            dropout_rate=config.dropout,
            broadcast_dropout=False,
            kernel_init=qkv_init,
            out_kernel_init=linear_init,
            decode=False,
            deterministic=False,
            rngs=rngs,
        )
        self.mlp_norm = LayerNorm(config.dim, rngs=rngs)
        self.mlp = nnx.Sequential(
            Linear(config.dim, config.mlp_dim, rngs=rngs),
            gelu,
            nnx.Dropout(config.dropout, rngs=rngs),
            Linear(config.mlp_dim, config.dim, rngs=rngs),
            nnx.Dropout(config.dropout, rngs=rngs),
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class ViT(nnx.Module):
    """Images (B, H, W, C) in, class logits (B, num_classes) out."""

    def __init__(self, config: ViTConfig, *, rngs: nnx.Rngs):
        self.config = config
        self.patch_embedding = Linear(config.patch_size**2 * config.channels, config.dim, rngs=rngs)
        self.cls_token = nnx.Param(token_init(rngs.params(), (1, 1, config.dim)))
        self.position_embedding = nnx.Param(
            token_init(rngs.params(), (1, 1 + config.num_patches, config.dim))
        )
        self.dropout = nnx.Dropout(config.dropout, rngs=rngs)
        self.blocks = nnx.List([EncoderBlock(config, rngs=rngs) for _ in range(config.depth)])
        self.norm = LayerNorm(config.dim, rngs=rngs)
        self.head = Linear(config.dim, config.num_classes, rngs=rngs)

    def __call__(self, images: jax.Array) -> jax.Array:
        x = self.patch_embedding(patchify(images, self.config.patch_size))
        cls = jnp.broadcast_to(self.cls_token[...], (len(x), 1, self.config.dim))
        x = jnp.concatenate([cls, x], axis=1) + self.position_embedding[...]
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, 0]))  # classify by the [CLS] token


def count_params(model: nnx.Module) -> int:
    return sum(p.size for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
