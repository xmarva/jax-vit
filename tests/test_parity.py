"""The Flax model against the notebook's PyTorch model: same weights, same numbers."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jax_vit.model import ViT, ViTConfig, count_params
from jax_vit.train import TrainConfig, make_optimizer, update

torch = pytest.importorskip("torch")
from torch_reference import VisionTransformer  # noqa: E402

SMALL = ViTConfig(dim=32, mlp_dim=64, depth=2, heads=4, dropout=0.0)


def make_torch_model(config: ViTConfig) -> VisionTransformer:
    torch.manual_seed(0)
    return VisionTransformer(
        embed_dim=config.dim,
        hidden_dim=config.mlp_dim,
        num_channels=config.channels,
        num_heads=config.heads,
        num_layers=config.depth,
        num_classes=config.num_classes,
        patch_size=config.patch_size,
        num_patches=config.num_patches,
        dropout=config.dropout,
    )


def copy_weights(source: VisionTransformer, target: ViT) -> None:
    config = target.config
    weights = {name: jnp.array(p.detach().numpy()) for name, p in source.named_parameters()}

    def copy_linear(module, name):
        module.kernel[...] = weights[f"{name}.weight"].T
        module.bias[...] = weights[f"{name}.bias"]

    def copy_norm(module, name):
        module.scale[...] = weights[f"{name}.weight"]
        module.bias[...] = weights[f"{name}.bias"]

    copy_linear(target.patch_embedding, "input_layer")
    # PyTorch flattens a patch as (C, P, P), Flax as (P, P, C).
    p, c = config.patch_size, config.channels
    kernel = weights["input_layer.weight"].reshape(config.dim, c, p, p)
    target.patch_embedding.kernel[...] = kernel.transpose(2, 3, 1, 0).reshape(-1, config.dim)

    target.cls_token[...] = weights["cls_token"]
    target.position_embedding[...] = weights["pos_embedding"]
    for i, block in enumerate(target.blocks):
        prefix = f"transformer.{i}"
        copy_norm(block.attention_norm, f"{prefix}.layer_norm_1")
        copy_norm(block.mlp_norm, f"{prefix}.layer_norm_2")
        copy_linear(block.mlp.layers[0], f"{prefix}.linear.0")
        copy_linear(block.mlp.layers[3], f"{prefix}.linear.3")

        attention = block.attention
        heads = (config.heads, config.dim // config.heads)
        qkv_weights = jnp.split(weights[f"{prefix}.attn.in_proj_weight"], 3)
        qkv_biases = jnp.split(weights[f"{prefix}.attn.in_proj_bias"], 3)
        projections = (attention.query, attention.key, attention.value)
        for projection, weight, bias in zip(projections, qkv_weights, qkv_biases):
            projection.kernel[...] = weight.T.reshape(config.dim, *heads)
            projection.bias[...] = bias.reshape(heads)
        out = weights[f"{prefix}.attn.out_proj.weight"]
        attention.out.kernel[...] = out.T.reshape(*heads, config.dim)
        attention.out.bias[...] = weights[f"{prefix}.attn.out_proj.bias"]
    copy_norm(target.norm, "mlp_head.0")
    copy_linear(target.head, "mlp_head.1")


def make_batch(size: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    images = rng.normal(size=(size, 32, 32, 3)).astype(np.float32)
    return images, rng.integers(0, 10, size)


def to_torch(images: np.ndarray):
    return torch.from_numpy(images.transpose(0, 3, 1, 2).copy())


def test_same_logits_at_full_size():
    config = ViTConfig()
    reference, model = make_torch_model(config).eval(), ViT(config, rngs=nnx.Rngs(0))
    assert count_params(model) == sum(p.numel() for p in reference.parameters())

    copy_weights(reference, model)
    images, _ = make_batch(4)
    with torch.no_grad():
        expected = reference(to_torch(images)).numpy()
    actual = nnx.jit(ViT.__call__)(nnx.view(model, deterministic=True), images)
    np.testing.assert_allclose(actual, expected, atol=2e-5)


def test_same_training_trajectory():
    """Loss, gradients, AdamW and the cosine schedule, compared over a whole short run."""
    steps, config = 10, TrainConfig(epochs=1, lr=3e-3, weight_decay=0.1)
    reference, model = make_torch_model(SMALL), ViT(SMALL, rngs=nnx.Rngs(0))
    copy_weights(reference, model)

    optimizer = make_optimizer(model, config, steps_per_epoch=steps)
    torch_optimizer = torch.optim.AdamW(
        reference.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(torch_optimizer, T_max=steps)

    images, labels = make_batch(16)
    torch_images, torch_labels = to_torch(images), torch.from_numpy(labels)
    step = nnx.jit(update)
    actual, expected = [], []
    for _ in range(steps):
        actual.append(float(step(model, optimizer, images, labels)[0]))
        loss = torch.nn.functional.cross_entropy(reference(torch_images), torch_labels)
        torch_optimizer.zero_grad()
        loss.backward()
        torch_optimizer.step()
        schedule.step()
        expected.append(loss.item())

    assert expected[0] - expected[-1] > 0.3  # the weights did move
    # Tight enough to notice a missing weight decay (2e-4) or an approximate GELU (9e-6).
    np.testing.assert_allclose(actual, expected, rtol=5e-6)


def test_same_initial_scale():
    """Fresh weights have the spread PyTorch gives them, layer by layer."""
    config = ViTConfig(depth=1)
    reference, model = make_torch_model(config), ViT(config, rngs=nnx.Rngs(0))
    drawn, copied = nnx.state(model, nnx.Param), ViT(config, rngs=nnx.Rngs(1))
    copy_weights(reference, copied)
    expected = dict(nnx.to_flat_state(nnx.state(copied, nnx.Param)))
    for path, param in nnx.to_flat_state(drawn):
        if path[-1] != "bias":  # Flax starts biases at zero
            std = float(expected[path][...].std())
            assert float(param[...].std()) == pytest.approx(std, rel=0.1, abs=1e-6), path
