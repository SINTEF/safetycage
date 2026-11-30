"""ModelModule for the frozen ConvNeXt backbone + trained head.

This is the integration contract on the model side. It takes CIFAR-10
images as ``CIFAR10DataModule(normalize=False)`` hands them over -- float
``(N, 3, 32, 32)`` in [0, 1] -- and exposes two layers to safetycage:

- ``features``: the 768 backbone outputs for each image;
- ``hidden``: the head's 128 hidden units (pre-ReLU from
  ``_get_pre_activations``, post-ReLU from ``_get_activations``).
"""
from typing import Any, Dict, List, Union

import numpy as np
import torch
import torch.nn.functional as F

from safetycage.modelmodule import ModelModule

from convnext import FeatureCache, MLPHead


class ConvNeXtModelModule(ModelModule):
    """Wraps backbone features + ``MLPHead`` so safetycage can read predictions and activations."""

    AVAILABLE_LAYERS = ("features", "hidden")

    def __init__(
        self,
        selected_layers: Union[str, List[str]] = "hidden",
        use_onehot_encoder: bool = False,
        model: MLPHead = None,
        features: FeatureCache = None,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            selected_layers: ``features``, ``hidden`` or both. (default: "hidden")
            use_onehot_encoder: Whether ``_get_predictions`` returns one-hot rows.
            model: The trained ``MLPHead``.
            features: The ``FeatureCache`` that runs the backbone.
        """
        super().__init__(selected_layers, use_onehot_encoder, model, **kwargs)
        invalid = [n for n in self.selected_layers if n not in self.AVAILABLE_LAYERS]
        if invalid:
            raise ValueError(f"Unsupported selected_layers: {invalid}. Choose from {list(self.AVAILABLE_LAYERS)}.")
        self.features = features
        self.model.eval()
        # Not selectable, so every selected layer gets the multivariate test in Mahalanobis.
        self.last_layer = "logits"

    @torch.no_grad()
    def _forward(self, x):
        f = torch.as_tensor(self.features(x))
        pre = self.model.fc1(f)
        logits = self.model.fc2(F.relu(pre))
        return f, pre, logits

    def _get_probabilities(self, x: np.ndarray) -> np.ndarray:
        return torch.softmax(self._forward(x)[2], dim=-1).numpy()

    def _get_predictions(self, x: np.ndarray) -> np.ndarray:
        predictions = self._get_probabilities(x).argmax(1)
        if self.use_onehot_encoder:
            return np.eye(10, dtype=np.float64)[predictions]
        return predictions.astype(np.int64)

    def _layers(self, x, post_relu: bool) -> Dict[str, np.ndarray]:
        f, pre, _ = self._forward(x)
        layers = {"features": f, "hidden": F.relu(pre) if post_relu else pre}
        return {name: layers[name].numpy().astype(np.float64) for name in self.selected_layers}

    def _get_activations(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        return self._layers(x, post_relu=True)

    def _get_pre_activations(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        return self._layers(x, post_relu=False)
