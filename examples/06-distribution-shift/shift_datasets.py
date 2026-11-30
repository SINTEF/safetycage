"""Shifted image sets for the distribution-shift example.

Everything here returns images in raw CIFAR-10 format -- uint8, channel-last
``(N, 32, 32, 3)``, the same as ``CIFAR10DataModule._load_data`` -- so any
pipeline turns them into model inputs with its own data module's
``_transform``.

Damaged images follow CIFAR-10-C's damage types and strengths for 32x32
images: Hendrycks & Dietterich (2019), *Benchmarking Neural Network
Robustness to Common Corruptions and Perturbations*,
https://arxiv.org/abs/1903.12261.
"""
from io import BytesIO

import numpy as np
from PIL import Image
from skimage.color import hsv2rgb, rgb2hsv
from skimage.filters import gaussian

# damage name -> parameter for strength 1..5
DAMAGES = {
    "gaussian_noise": (0.04, 0.06, 0.08, 0.09, 0.10),  # std on [0, 1] pixels
    "gaussian_blur": (0.4, 0.6, 0.7, 0.8, 1.0),  # sigma in pixels
    "contrast": (0.75, 0.5, 0.4, 0.3, 0.15),  # scale around the mean
    "brightness": (0.05, 0.1, 0.15, 0.2, 0.3),  # added to HSV value
    "jpeg": (80, 65, 58, 50, 40),  # JPEG quality
    "pixelate": (0.95, 0.9, 0.85, 0.75, 0.65),  # downscale factor
}


def _to_uint8(x):
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


def _per_image(images, fn):
    return np.stack([fn(img) for img in images])


def damage(images: np.ndarray, kind: str, strength: int, seed: int = 0) -> np.ndarray:
    """Apply one damage at one strength to a batch of raw CIFAR-10 images.

    Args:
        images: uint8 array ``(N, 32, 32, 3)``.
        kind: One of ``DAMAGES``.
        strength: 1 (mild) to 5 (strongest).
        seed: Seed for the random noise; only ``gaussian_noise`` uses it.

    Returns:
        uint8 array, same shape as ``images``.
    """
    if kind not in DAMAGES:
        raise ValueError(f"Unknown damage {kind!r}. Choose from {list(DAMAGES)}.")
    if strength not in range(1, 6):
        raise ValueError(f"strength must be 1 to 5, got {strength}.")
    c = DAMAGES[kind][strength - 1]
    x = images.astype(np.float64) / 255.0

    if kind == "gaussian_noise":
        x = x + np.random.default_rng(seed).normal(0, c, x.shape)
    elif kind == "gaussian_blur":
        x = _per_image(x, lambda img: gaussian(img, sigma=c, channel_axis=-1))
    elif kind == "contrast":
        # per-channel mean, as in CIFAR-10-C
        means = x.mean(axis=(1, 2), keepdims=True)
        x = (x - means) * c + means
    elif kind == "brightness":
        def brighten(img):
            hsv = rgb2hsv(img)
            hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
            return hsv2rgb(hsv)
        x = _per_image(x, brighten)
    elif kind == "jpeg":
        def compress(img):
            buffer = BytesIO()
            Image.fromarray(img).save(buffer, "JPEG", quality=c)
            return np.asarray(Image.open(buffer))
        return _per_image(images, compress).astype(np.uint8)
    elif kind == "pixelate":
        size = int(32 * c)
        def pixelate(img):
            small = Image.fromarray(img).resize((size, size), Image.BOX)
            return np.asarray(small.resize((32, 32), Image.BOX))
        return _per_image(images, pixelate).astype(np.uint8)

    return _to_uint8(x)


def fixed_subset(y: np.ndarray, per_class: int = 100, seed: int = 0) -> np.ndarray:
    """Sorted indices of ``per_class`` images per label, chosen once with ``seed``."""
    rng = np.random.default_rng(seed)
    picks = [rng.choice(np.flatnonzero(y == label), per_class, replace=False) for label in np.unique(y)]
    return np.sort(np.concatenate(picks))


def damaged_cifar10(x_test: np.ndarray, y_test: np.ndarray, seed: int = 0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every damage at every strength, on the same 1000 test images.

    Args:
        x_test: Raw CIFAR-10 test images, uint8 ``(N, 32, 32, 3)``.
        y_test: Their labels.
        seed: Seed for the random noise. The image subset is always the same.

    Returns:
        ``{"<damage>/<strength>": (images, labels)}``, 30 entries.
    """
    idx = fixed_subset(y_test)
    images, labels = x_test[idx], np.asarray(y_test)[idx].astype(np.int64)
    return {
        f"{kind}/{strength}": (damage(images, kind, strength, seed=seed), labels)
        for kind in DAMAGES
        for strength in range(1, 6)
    }


# Images from other datasets: there is no correct CIFAR-10 class for any of them.
OUTSIDE = ("svhn", "cifar100", "dtd", "random_noise")


def to_cifar_format(images) -> np.ndarray:
    """Centre square crop, RGB, resize to 32x32 -> uint8 ``(N, 32, 32, 3)``."""
    out = []
    for img in images:
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        w, h = img.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        img = img.crop((left, top, left + side, top + side)).resize((32, 32), Image.BILINEAR)
        out.append(np.asarray(img))
    return np.stack(out).astype(np.uint8)


def _sample(n_total, n):
    """Indices of ``n`` items out of ``n_total``, always the same (seed 0)."""
    return np.sort(np.random.default_rng(0).choice(n_total, min(n, n_total), replace=False))


def outside_datasets(data_dir, seed: int = 0, n: int = 2000, n_noise: int = 1000,
                     download: bool = True, only=OUTSIDE) -> dict[str, np.ndarray]:
    """Images from outside CIFAR-10, in raw CIFAR-10 format.

    SVHN (house numbers, test split), CIFAR-100 (test split) and DTD
    (Describable Textures Dataset, all three splits pooled, since its test
    split alone has fewer than 2000 images) are downloaded through
    torchvision into ``data_dir`` and subsampled to ``n`` images, always the
    same ones. ``random_noise`` is ``n_noise`` uniform random images drawn
    with ``seed``.

    Args:
        data_dir: Where torchvision stores the downloads.
        seed: Seed for the random-noise images.
        n: Images per downloaded dataset.
        n_noise: Number of random-noise images.
        download: Let torchvision download missing datasets.
        only: Which of ``OUTSIDE`` to build.

    Returns:
        ``{name: images}`` for each name in ``only``.
    """
    unknown = [name for name in only if name not in OUTSIDE]
    if unknown:
        raise ValueError(f"Unknown outside dataset(s) {unknown}. Choose from {list(OUTSIDE)}.")

    sets = {}
    if "svhn" in only or "cifar100" in only or "dtd" in only:
        from torchvision import datasets

        root = str(data_dir)
        if "svhn" in only:
            svhn = datasets.SVHN(root, split="test", download=download)
            sets["svhn"] = svhn.data[_sample(len(svhn.data), n)].transpose(0, 2, 3, 1).astype(np.uint8)
        if "cifar100" in only:
            cifar100 = datasets.CIFAR100(root, train=False, download=download)
            sets["cifar100"] = np.asarray(cifar100.data)[_sample(len(cifar100.data), n)]
        if "dtd" in only:
            splits = [datasets.DTD(root, split=split, download=download) for split in ("train", "val", "test")]
            files = [f for split in splits for f in split._image_files]
            sets["dtd"] = to_cifar_format(Image.open(files[i]) for i in _sample(len(files), n))
    if "random_noise" in only:
        sets["random_noise"] = np.random.default_rng(seed).integers(0, 256, (n_noise, 32, 32, 3), dtype=np.uint8)
    return {name: sets[name] for name in only}
