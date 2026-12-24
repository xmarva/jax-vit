import hashlib
import io
import pickle
import tarfile

import numpy as np
import pytest

from jax_vit import data


@pytest.fixture
def fake_cifar10(tmp_path, monkeypatch):
    """A tiny archive in the official format whose classes differ by brightness."""
    rng = np.random.default_rng(0)
    archive = tmp_path / "cifar-10-python.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            labels = rng.integers(0, 10, 100)
            pixels = labels[:, None] * 25 + rng.integers(0, 20, (100, 3072))
            content = pickle.dumps({b"data": pixels.astype(np.uint8), b"labels": labels.tolist()})
            info = tarfile.TarInfo(f"cifar-10-batches-py/{name}")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    monkeypatch.setattr(data, "MD5", hashlib.md5(archive.read_bytes()).hexdigest())
    return tmp_path
