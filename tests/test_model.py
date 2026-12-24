import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jax_vit.model import ViT, ViTConfig, patchify

TINY = ViTConfig(patch_size=8, dim=16, mlp_dim=32, depth=1, heads=2)


def test_patchify_keeps_patches_together_in_row_major_order():
    images = jax.random.normal(jax.random.key(0), (2, 32, 32, 3))
    patches = patchify(images, 8)
    assert patches.shape == (2, 16, 8 * 8 * 3)
    # Patch 6 is in row 1, column 2 of the 4 x 4 grid.
    np.testing.assert_array_equal(patches[1, 6], images[1, 8:16, 16:24].reshape(-1))


def test_dropout_is_active_only_in_training_mode():
    model = ViT(TINY, rngs=nnx.Rngs(0))
    images = jnp.ones((2, 32, 32, 3))
    forward = nnx.jit(ViT.__call__)
    assert not jnp.allclose(forward(model, images), forward(model, images))
    frozen = nnx.view(model, deterministic=True)
    np.testing.assert_array_equal(forward(frozen, images), forward(frozen, images))


@pytest.mark.parametrize("bad", [{"patch_size": 5}, {"heads": 3}])
def test_config_rejects_sizes_that_do_not_divide(bad):
    with pytest.raises(ValueError, match="not divisible"):
        ViTConfig(**bad)
