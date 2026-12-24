import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_vit import data


def unique_split(size: int) -> data.Split:
    return data.Split(np.zeros((size, 32, 32, 3), np.uint8), np.arange(size))


def test_train_and_val_never_overlap(monkeypatch):
    monkeypatch.setattr(data, "download", lambda _: None)
    monkeypatch.setattr(data, "read_archive", lambda _: (unique_split(50_000), unique_split(10)))
    train, val, _ = data.load_cifar10("unused", val_size=5000, seed=42)
    assert (len(train), len(val)) == (45_000, 5000)
    assert len(np.union1d(train.labels, val.labels)) == 50_000


def test_read_archive_restores_image_layout(fake_cifar10):
    train, test = data.read_archive(data.download(fake_cifar10))
    assert train.images.shape == (500, 32, 32, 3) and test.images.shape == (100, 32, 32, 3)
    # The brightness of an image encodes its class, so images and labels are still aligned.
    np.testing.assert_array_equal(train.images.mean((1, 2, 3)) // 25, train.labels)


def test_corrupted_archive_is_rejected(tmp_path):
    (tmp_path / "cifar-10-python.tar.gz").write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="corrupted"):
        data.download(tmp_path)


def test_batches_visit_every_image_at_most_once():
    epoch = list(data.batches(unique_split(100), 32, np.random.default_rng(0)))
    seen = np.concatenate([batch.labels for batch in epoch])
    assert [len(batch) for batch in epoch] == [32, 32, 32]
    assert len(np.unique(seen)) == 96


def test_augment_is_a_flip_and_a_crop_of_at_least_80_percent():
    # Pixel values equal their column index, so the output shows where each column came from.
    columns = jnp.broadcast_to(jnp.arange(32.0)[None, None, :, None], (256, 32, 32, 3))
    out = np.asarray(data.augment(jax.random.key(0), columns))
    assert out.shape == columns.shape
    assert out.min() >= 0 and out.max() <= 31

    slope = np.diff(out[:, 0, 4:28, 0], axis=1).mean(axis=1)  # source columns per output column
    assert 0.35 < (slope < 0).mean() < 0.65  # about half are flipped
    assert 0.8 < np.abs(slope).min() and np.abs(slope).max() <= 1.001
    assert np.abs(slope).std() > 0.01  # crops differ between images


def test_normalize_uses_channel_statistics():
    pixels = jnp.array(data.MEAN)[None] * 255
    np.testing.assert_allclose(data.normalize(pixels), 0, atol=1e-6)
