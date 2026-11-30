"""Tests for the ConvNeXt pieces of examples/06-distribution-shift.

A small fake backbone stands in for ConvNeXt, so these run without the
weights file.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
from torch import nn  # noqa: E402

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "06-distribution-shift"
sys.path.insert(0, str(EXAMPLE_DIR))

from convnext import FeatureCache, MLPHead, load_backbone, train_head  # noqa: E402
from convnext_modelmodule import ConvNeXtModelModule  # noqa: E402


class FakeBackbone(nn.Module):
    """(N, 3, H, W) -> (N, 768); counts how many images it has seen."""

    pretrained_cfg = {"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)}

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.lin = nn.Linear(3, 768)
        self.calls = 0
        self.last_size = None

    def forward(self, x):
        self.calls += len(x)
        self.last_size = tuple(x.shape[-2:])
        return self.lin(x.mean((2, 3)))


def images(n=10, seed=0):
    return np.random.default_rng(seed).random((n, 3, 32, 32), dtype=np.float32)


def test_feature_cache_upscales_and_returns_768(tmp_path):
    backbone = FakeBackbone()
    features = FeatureCache(backbone, tmp_path)(images())
    assert features.shape == (10, 768) and features.dtype == np.float32
    assert backbone.last_size == (160, 160)


def test_cache_hits_for_subset_and_new_instance(tmp_path):
    backbone, x = FakeBackbone(), images()
    full = FeatureCache(backbone, tmp_path)(x)
    assert backbone.calls == 10
    subset = FeatureCache(backbone, tmp_path)(x[[2, 5]])  # new instance, reads the disk cache
    assert backbone.calls == 10
    np.testing.assert_allclose(subset, full[[2, 5]])


def test_cache_computes_only_new_images(tmp_path):
    backbone, x = FakeBackbone(), images()
    cache = FeatureCache(backbone, tmp_path)
    cache(x[:6])
    out = cache(x)
    assert backbone.calls == 10 and out.shape == (10, 768)


def make_module(tmp_path, layers="hidden"):
    torch.manual_seed(0)
    return ConvNeXtModelModule(layers, model=MLPHead(), features=FeatureCache(FakeBackbone(), tmp_path))


def test_modelmodule_layers(tmp_path):
    mm, x = make_module(tmp_path, ["features", "hidden"]), images()
    acts, pre = mm._get_activations(x), mm._get_pre_activations(x)
    assert set(acts) == {"features", "hidden"}
    assert acts["features"].shape == (10, 768) and acts["hidden"].shape == (10, 128)
    assert acts["hidden"].dtype == np.float64
    assert (acts["hidden"] >= 0).all() and (pre["hidden"] < 0).any()
    np.testing.assert_allclose(np.maximum(pre["hidden"], 0), acts["hidden"], rtol=1e-6)
    assert mm.last_layer == "logits"


def test_modelmodule_predictions(tmp_path):
    mm, x = make_module(tmp_path), images()
    probs = mm._get_probabilities(x)
    assert probs.shape == (10, 10) and probs.sum(1) == pytest.approx(np.ones(10))
    assert np.array_equal(mm._get_predictions(x), probs.argmax(1))
    assert set(mm._get_activations(x)) == {"hidden"}


def test_modelmodule_rejects_unknown_layer(tmp_path):
    with pytest.raises(ValueError):
        make_module(tmp_path, "fc9")


def test_load_backbone_missing_weights_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="huggingface.co/timm/convnext_tiny"):
        load_backbone(tmp_path / "nope.safetensors")


def test_train_head_is_deterministic():
    f = np.random.default_rng(0).normal(size=(300, 768)).astype(np.float32)
    y = np.arange(300) % 10
    a, b = train_head(f, y, epochs=2), train_head(f, y, epochs=2)
    assert torch.equal(a.fc1.weight, b.fc1.weight)
    assert not a.training
