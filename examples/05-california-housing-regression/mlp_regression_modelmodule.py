"""ModelModule for the California Housing MLP regressor.

This is the integration contract on the model side: safetycage reaches the
network only through these methods. SpardacusRegressor is the only method
this wraps for -- it needs predictions (to compute residuals) and
activations (to project), and nothing else, so there is no
``_get_probabilities`` here the way the classification ModelModules have
(nothing to apply softmax to).

Layer names are the *blocks* of the MLP, not the individual ``nn.Module``
children -- same convention as examples/01-mnist/mlp_modelmodule.py. Only
the two hidden blocks are exposed: the final ``dense_3`` is the scalar
output itself, not a hidden representation to project SPARDA onto.
"""
from collections import OrderedDict
from typing import Any, Dict, List, Union

import numpy as np
import torch
import torch.nn as nn

from safetycage.modelmodule import ModelModule

# block name -> (module producing the pre-activation, module producing the activation)
LAYER_BLOCKS = OrderedDict(
    [
        ("dense_1", ("dense_1", "relu_1")),
        ("dense_2", ("dense_2", "relu_2")),
    ]
)


class MLPRegressionModelModule(ModelModule):
    """Wraps the PyTorch MLP regressor so safetycage can read predictions and activations."""

    AVAILABLE_LAYERS = tuple(LAYER_BLOCKS)

    def __init__(
        self,
        selected_layers: Union[str, List[str]],
        model: nn.Module,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            selected_layers: Any of ``dense_1``, ``dense_2``.
            model: The ``MLP`` regressor.
            device: Where to run the forward passes. (default: "cpu")
            batch_size: Forward-pass batch size. Activations are held in memory
                for every sample passed in, so this only bounds peak activation
                memory on the GPU, not the returned arrays. (default: 512)
        """
        super().__init__(selected_layers, use_onehot_encoder=False, model=model, **kwargs)

        invalid = [n for n in self.selected_layers if n not in self.AVAILABLE_LAYERS]
        if invalid:
            raise ValueError(
                f"Unsupported selected_layers: {invalid}. "
                f"Choose from {list(self.AVAILABLE_LAYERS)}."
            )

        self.device = torch.device(kwargs.get("device", "cpu"))
        self.batch_size = kwargs.get("batch_size", 512)

        self.model = model.to(self.device)
        self.model.eval()

        self._modules_by_name = {
            name.rsplit(".", 1)[-1]: module
            for name, module in self.model.named_modules()
            if name
        }

        missing = [
            name
            for block in self.selected_layers
            for name in LAYER_BLOCKS[block]
            if name not in self._modules_by_name
        ]
        if missing:
            raise ValueError(
                f"Model has no submodule(s) named {missing}. This ModelModule "
                "expects the named layers built by "
                "examples/05-california-housing-regression/mlp.py."
            )

    def _to_tensor(self, x: Any) -> torch.Tensor:
        """Accept numpy or torch, single sample or batch."""
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(np.asarray(x, dtype=np.float32))

        x = x.to(device=self.device, dtype=torch.float32)

        return x.unsqueeze(0) if x.ndim == 1 else x

    @torch.no_grad()
    def _forward_capture(self, x: Any, module_names: List[str]) -> Dict[str, np.ndarray]:
        """Run the model, capturing the output of each named submodule.

        Forward hooks rather than a rebuilt sub-network, so the captured
        values are the ones the real model produces.
        """
        x = self._to_tensor(x)

        captured: Dict[str, List[torch.Tensor]] = {name: [] for name in module_names}
        handles = []

        def make_hook(name: str):
            def hook(_module, _inputs, output):
                captured[name].append(output.detach().flatten(start_dim=1).cpu())

            return hook

        for name in module_names:
            handles.append(self._modules_by_name[name].register_forward_hook(make_hook(name)))

        try:
            for start in range(0, len(x), self.batch_size):
                self.model(x[start : start + self.batch_size])
        finally:
            for handle in handles:
                handle.remove()

        return {
            name: torch.cat(batches).numpy().astype(np.float64)
            for name, batches in captured.items()
        }

    def _get_predictions(self, x: np.ndarray) -> np.ndarray:
        """Predicted continuous value, shape ``(N,)``. No argmax, no softmax --
        the model's raw scalar output is the prediction."""
        with torch.no_grad():
            return self.model(self._to_tensor(x)).cpu().numpy().astype(np.float64)

    def _get_activations(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Post-ReLU output of each selected block, keyed by block name.

        SpardacusRegressor indexes this by a single chosen layer name, then
        projects it with SPARDA -- same 2D-array-aligned-with-input-rows
        contract SPARDACUS relies on for classification.
        """
        wanted = {block: LAYER_BLOCKS[block][1] for block in self.selected_layers}
        captured = self._forward_capture(x, list(wanted.values()))

        return {block: captured[name] for block, name in wanted.items()}

    def _get_pre_activations(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Linear output of each selected block, before the ReLU nonlinearity."""
        wanted = {block: LAYER_BLOCKS[block][0] for block in self.selected_layers}
        captured = self._forward_capture(x, list(wanted.values()))

        return {block: captured[name] for block, name in wanted.items()}
