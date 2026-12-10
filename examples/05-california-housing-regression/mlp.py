from collections import OrderedDict

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Two-hidden-layer MLP regressor: input -> 64 -> 32 -> 1.

    Layers are named so forward hooks can pull activations out by name, same
    convention as examples/01-mnist/mlp.py. No output activation -- this
    predicts a continuous value directly, trained with MSE.

    Architecture matches the one used throughout the SpardacusRegressor
    investigation (scratch/spardacus_regressor/common.py), so results here
    are directly comparable to docs/design/spardacus-regressor.md.
    """

    def __init__(self, input_features: int, h1: int = 64, h2: int = 32) -> None:
        """
        Args:
            input_features: Number of input features.
            h1: Width of the first hidden layer.
            h2: Width of the second (penultimate) hidden layer.
        """
        super().__init__()
        layers = OrderedDict(
            [
                ("dense_1", nn.Linear(input_features, h1)),
                ("relu_1", nn.ReLU()),
                ("dense_2", nn.Linear(h1, h2)),
                ("relu_2", nn.ReLU()),
                ("dense_3", nn.Linear(h2, 1)),
            ]
        )
        self.mlp = nn.Sequential(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flattens anything past the batch dimension, then squeezes to (N,)."""
        return self.mlp(x.flatten(start_dim=1)).squeeze(-1)
