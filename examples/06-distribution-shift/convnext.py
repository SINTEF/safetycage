"""A frozen ImageNet-pretrained ConvNeXt-Tiny with a small trained head.

The backbone turns each CIFAR-10 image (upscaled to 160x160) into 768
numbers; the head ``768 -> 128 (ReLU) -> 10`` is the only part trained on
CIFAR-10. Running the backbone is the slow step (about 30 ms per image on a
CPU), so ``FeatureCache`` keeps every image's 768 numbers on disk.

Weights: download ``model.safetensors`` from WEIGHTS_URL and save it as
WEIGHTS_PATH.
"""
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

EXAMPLE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"
WEIGHTS_PATH = EXAMPLE_DIR / "weights" / f"{MODEL_NAME}.safetensors"
WEIGHTS_URL = f"https://huggingface.co/timm/{MODEL_NAME}"
RESOLUTION = 160


def load_backbone(weights_path: Path = WEIGHTS_PATH) -> nn.Module:
    """ConvNeXt-Tiny without its classifier, in eval mode, from a local weights file."""
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"ConvNeXt weights not found at {weights_path}. Download model.safetensors from "
            f"{WEIGHTS_URL} and save it there."
        )
    import timm

    backbone = timm.create_model(
        MODEL_NAME, pretrained=True, num_classes=0,
        pretrained_cfg_overlay=dict(file=str(weights_path)),
    )
    return backbone.eval()


class MLPHead(nn.Module):
    """768 -> 128 (ReLU) -> 10."""

    def __init__(self, d_in: int = 768, d_hidden: int = 128, n_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, n_classes)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def train_head(features: np.ndarray, y: np.ndarray, seed: int = 42, epochs: int = 40) -> MLPHead:
    """Train the head on backbone features (AdamW, lr 1e-3, weight decay 1e-2, batch 256)."""
    torch.manual_seed(seed)
    head = MLPHead(d_in=features.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    x, y = torch.as_tensor(features, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    for _ in range(epochs):
        order = torch.randperm(len(x))
        for i in range(0, len(x), 256):
            idx = order[i:i + 256]
            loss = F.cross_entropy(head(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


class FeatureCache:
    """Backbone features for images, computed once per distinct image and kept on disk.

    Each image is keyed by a hash of its pixels, so asking again for any
    images seen before -- a subset, a different order, another process --
    reads them back instead of running the backbone. New features are saved
    as one ``.npz`` chunk per call.
    """

    def __init__(self, backbone: nn.Module, cache_dir: Path, device: str = "cpu", batch_size: int = 64):
        self.backbone = backbone.to(device).eval()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.batch_size = batch_size
        self._features = {}
        for chunk in sorted(self.cache_dir.glob("*.npz")):
            with np.load(chunk) as data:
                self._features.update(zip(data["keys"], data["features"]))

    @staticmethod
    def _keys(images):
        return [hashlib.sha1(img.tobytes()).hexdigest() for img in images]

    @torch.no_grad()
    def _compute(self, images):
        cfg = self.backbone.pretrained_cfg
        mean = torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)
        out, start = [], time.time()
        for i in range(0, len(images), self.batch_size):
            x = torch.as_tensor(images[i:i + self.batch_size])
            x = F.interpolate(x, size=(RESOLUTION, RESOLUTION), mode="bilinear", align_corners=False)
            out.append(self.backbone(((x - mean) / std).to(self.device)).cpu().numpy())
            if (i // self.batch_size) % 20 == 0:
                print(f"  ConvNeXt features: {i + len(x)}/{len(images)} ({time.time() - start:.0f}s)", flush=True)
        return np.concatenate(out).astype(np.float32)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        """Features ``(N, 768)`` for float images ``(N, 3, 32, 32)`` in [0, 1]."""
        images = np.ascontiguousarray(images, dtype=np.float32)
        keys = self._keys(images)
        first_seen = {}  # each new image once, even if it appears twice in this call
        for i, k in enumerate(keys):
            if k not in self._features:
                first_seen.setdefault(k, i)
        if first_seen:
            new_keys, missing = list(first_seen), list(first_seen.values())
            new = self._compute(images[missing])
            chunk = hashlib.sha1("".join(new_keys).encode()).hexdigest()
            np.savez(self.cache_dir / f"{chunk}.npz", keys=np.array(new_keys), features=new)
            self._features.update(zip(new_keys, new))
        return np.stack([self._features[k] for k in keys])
