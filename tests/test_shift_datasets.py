"""Tests for the shifted image sets in examples/06-distribution-shift/shift_datasets.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage")
pytest.importorskip("PIL")

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "06-distribution-shift"
sys.path.insert(0, str(EXAMPLE_DIR))

from shift_datasets import (  # noqa: E402
    DAMAGES, OUTSIDE, damage, damaged_cifar10, fixed_subset, outside_datasets, to_cifar_format,
)


def random_images(n=4, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)


def cifar_like_images(n=8, seed=0):
    """Smooth mid-grey images with some structure, so every damage visibly changes them."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:32, 0:32] / 31.0
    images = []
    for _ in range(n):
        a, b, c = rng.uniform(0.2, 0.8, 3)
        base = 0.3 + 0.4 * (a * xx + (1 - a) * yy)
        rgb = np.stack([base, base * b + 0.2 * (1 - b), base * c + 0.1], -1)
        checker = 0.1 * (((xx * 8).astype(int) + (yy * 8).astype(int)) % 2)[..., None]
        images.append(np.clip(rgb + checker, 0, 1))
    return np.round(np.stack(images) * 255).astype(np.uint8)


def test_damages_have_five_strengths_each():
    assert set(DAMAGES) == {"gaussian_noise", "gaussian_blur", "contrast", "brightness", "jpeg", "pixelate"}
    assert DAMAGES["gaussian_noise"] == (0.04, 0.06, 0.08, 0.09, 0.10)
    assert DAMAGES["jpeg"] == (80, 65, 58, 50, 40)
    assert all(len(v) == 5 for v in DAMAGES.values())


def test_damage_keeps_format():
    x = random_images()
    for kind in DAMAGES:
        for strength in (1, 5):
            out = damage(x, kind, strength)
            assert out.shape == x.shape and out.dtype == np.uint8, kind


def test_stronger_damage_changes_more():
    x = cifar_like_images()
    for kind in DAMAGES:
        d1 = np.abs(damage(x, kind, 1).astype(int) - x).mean()
        d5 = np.abs(damage(x, kind, 5).astype(int) - x).mean()
        assert d5 > d1 > 0, kind


def test_noise_depends_on_seed_only():
    x = cifar_like_images()
    assert np.array_equal(damage(x, "gaussian_noise", 3, seed=1), damage(x, "gaussian_noise", 3, seed=1))
    assert not np.array_equal(damage(x, "gaussian_noise", 3, seed=1), damage(x, "gaussian_noise", 3, seed=2))
    assert np.array_equal(damage(x, "jpeg", 3, seed=1), damage(x, "jpeg", 3, seed=2))


def test_damage_rejects_bad_input():
    x = random_images()
    with pytest.raises(ValueError):
        damage(x, "fog", 1)
    with pytest.raises(ValueError):
        damage(x, "jpeg", 6)
    with pytest.raises(ValueError):
        damage(x, "jpeg", 0)


def test_fixed_subset_is_balanced_and_stable():
    y = np.repeat(np.arange(10), 1000)
    idx = fixed_subset(y)
    assert len(idx) == 1000 and np.all(np.bincount(y[idx]) == 100)
    assert np.array_equal(idx, np.sort(idx))
    assert np.array_equal(idx, fixed_subset(y))


def test_damaged_cifar10_keys_and_labels():
    y = np.repeat(np.arange(10), 120)
    x = random_images(len(y))
    sets = damaged_cifar10(x, y, seed=0)
    assert len(sets) == 30 and "pixelate/5" in sets and "gaussian_noise/1" in sets
    images, labels = sets["contrast/2"]
    assert images.shape == (1000, 32, 32, 3) and images.dtype == np.uint8
    assert np.array_equal(labels, y[fixed_subset(y)])


def test_to_cifar_format_handles_shapes():
    from PIL import Image

    images = [
        np.zeros((40, 60, 3), np.uint8),  # wide RGB array
        np.zeros((20, 20), np.uint8),  # grayscale array
        Image.new("RGBA", (50, 30)),  # PIL image with alpha
    ]
    out = to_cifar_format(images)
    assert out.shape == (3, 32, 32, 3) and out.dtype == np.uint8


def test_random_noise_depends_on_seed(tmp_path):
    def noise(seed):
        return outside_datasets(tmp_path, seed=seed, download=False, only=("random_noise",))["random_noise"]

    a, b, c = noise(1), noise(1), noise(2)
    assert a.shape == (1000, 32, 32, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_outside_datasets_rejects_unknown_name(tmp_path):
    with pytest.raises(ValueError):
        outside_datasets(tmp_path, download=False, only=("imagenet",))


DATA = EXAMPLE_DIR / "data"


@pytest.mark.skipif(not DATA.exists(), reason="outside datasets not downloaded")
def test_outside_datasets_format():
    sets = outside_datasets(DATA, download=False)
    assert set(sets) == set(OUTSIDE)
    for name in ("svhn", "cifar100", "dtd"):
        assert sets[name].shape == (2000, 32, 32, 3) and sets[name].dtype == np.uint8, name
    assert np.array_equal(sets["svhn"], outside_datasets(DATA, seed=5, download=False, only=("svhn",))["svhn"])
