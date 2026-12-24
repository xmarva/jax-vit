"""CIFAR-10: download, a leak-free train/val split, and augmentation that runs on the device."""

import hashlib
import pickle
import tarfile
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"
MEAN = (0.49139968, 0.48215841, 0.44653091)
STD = (0.24703223, 0.24348513, 0.26158784)
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
)  # fmt: skip


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Split:
    images: np.ndarray  # uint8, (N, 32, 32, 3)
    labels: np.ndarray  # int32, (N,)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index) -> "Split":
        return Split(self.images[index], self.labels[index])


def download(data_dir: str | Path) -> Path:
    """Fetch the CIFAR-10 archive unless it is already there, and verify its checksum."""
    archive = Path(data_dir) / "cifar-10-python.tar.gz"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL} (170 MB)")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(archive)
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != MD5:
            raise ValueError(f"{archive} is corrupted: delete it and try again")
    return archive


def read_archive(archive: Path) -> tuple[Split, Split]:
    """Read the official 50,000 training and 10,000 test images."""
    batches = {}
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name).name
            if name.startswith(("data_batch_", "test_batch")):
                raw = pickle.load(tar.extractfile(member), encoding="bytes")
                images = raw[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                batches[name] = Split(images, np.asarray(raw[b"labels"], np.int32))
    train = [batches[f"data_batch_{i}"] for i in range(1, 6)]
    images = np.concatenate([batch.images for batch in train])
    labels = np.concatenate([batch.labels for batch in train])
    return Split(images, labels), batches["test_batch"]


def load_cifar10(data_dir: str | Path, val_size: int, seed: int) -> tuple[Split, Split, Split]:
    """Return disjoint train and val splits, and the official test split."""
    train, test = read_archive(download(data_dir))
    # One permutation cut in two. The notebook draws two, which puts 90% of val into train.
    order = np.random.default_rng(seed).permutation(len(train))
    return train[order[val_size:]], train[order[:val_size]], test


def batches(split: Split, batch_size: int, rng: np.random.Generator) -> Iterator[Split]:
    """One shuffled epoch of equally sized batches; the incomplete last one is dropped."""
    order = rng.permutation(len(split))
    for start in range(0, len(split) - batch_size + 1, batch_size):
        yield split[order[start : start + batch_size]]


def normalize(images: jax.Array) -> jax.Array:
    """uint8 pixels to floats with zero mean and unit variance per channel."""
    return (images / 255.0 - jnp.array(MEAN)) / jnp.array(STD)


def augment(key: jax.Array, images: jax.Array) -> jax.Array:
    """Random horizontal flip and random resized crop, drawn separately for every image."""
    return jax.vmap(_augment_one)(jax.random.split(key, len(images)), images)


def _augment_one(
    key: jax.Array,
    image: jax.Array,
    area: tuple[float, float] = (0.8, 1.0),
    ratio: tuple[float, float] = (0.9, 1.1),
) -> jax.Array:
    flip_key, area_key, ratio_key, offset_key = jax.random.split(key, 4)
    image = jnp.where(jax.random.bernoulli(flip_key), image[:, ::-1], image)

    size = jnp.array(image.shape[:2])
    area = jax.random.uniform(area_key, minval=area[0], maxval=area[1])
    log_ratio = jax.random.uniform(ratio_key, minval=jnp.log(ratio[0]), maxval=jnp.log(ratio[1]))
    # Crop sides relative to the image: height * width == area, width / height == ratio.
    crop = jnp.sqrt(area * jnp.exp(jnp.array([-log_ratio, log_ratio])))
    crop = jnp.minimum(crop, 1.0)
    offset = jax.random.uniform(offset_key, (2,)) * (1 - crop) * size
    return jax.image.scale_and_translate(
        image.astype(jnp.float32),
        image.shape,
        spatial_dims=(0, 1),
        scale=1 / crop,
        translation=-offset / crop,
        method="linear",
        antialias=False,
    )
