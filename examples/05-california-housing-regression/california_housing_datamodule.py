"""DataModule for California Housing (regression).

This is the integration contract on the data side, adapted for a continuous
target. SpardacusRegressor reads ``data_train``/``data_val``/``data_test``
from here, same as any classification method -- but it never touches
``classes``/``num_classes`` (there's nothing to condition on with no
classes), so those exist only to satisfy ``DataModule``'s abstract
interface, not because they mean anything for this dataset.

Each split is an ``(x, y)`` tuple of numpy float32 arrays: ``x`` is
``(N, 8)`` standardized features, ``y`` is ``(N,)`` standardized target
(California's median house value, in units of $100k before standardizing).
Standardization uses fixed constants computed once over the full dataset
(``CALIFORNIA_X_MEAN``/``_STD``, ``CALIFORNIA_Y_MEAN``/``_STD``) rather than
being re-fit per DataModule instance -- same reasoning as
``cifar10_datamodule.py``'s hardcoded ``CIFAR10_MEAN``/``STD``: the model
and cage halves are separate ``DataModule`` instances, and if each fit its
own statistics from its own half, the model would see cage-half inputs
standardized slightly differently than what it was trained on.
"""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.datasets import fetch_california_housing

from safetycage.datamodule import DataModule

# DataModule.__init__ calls Path(data_dir) with no None check, so a None
# default would raise TypeError. Supply a concrete one.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"

# Computed once over the full 20640-row dataset (fetch_california_housing()).
CALIFORNIA_X_MEAN = np.array([3.8707, 28.6395, 5.4290, 1.0967, 1425.4767, 3.0707, 35.6319, -119.5697])
CALIFORNIA_X_STD = np.array([1.8998, 12.5852, 2.4741, 0.4739, 1132.4622, 10.3860, 2.1359, 2.0035])
CALIFORNIA_Y_MEAN = 2.0686
CALIFORNIA_Y_STD = 1.1539


class CaliforniaHousingDataModule(DataModule):
    """California Housing as (N, 8) standardized features -> (N,) standardized target."""

    def __init__(
        self,
        data_dir: Optional[str] = None,
        from_cache: bool = True,
        batch_size: int = 32,
        val_split: float = 0.1,
        random_state: int = 42,
        device: str = "cpu",
        x_train: Optional[Any] = None,
        y_train: Optional[Any] = None,
        x_val: Optional[Any] = None,
        y_val: Optional[Any] = None,
        x_test: Optional[Any] = None,
        y_test: Optional[Any] = None,
    ) -> None:
        """
        Args:
            data_dir: Where sklearn caches California Housing. (default: ``./data``)
            from_cache: Passed to the base class. sklearn skips the download
                whenever the file is already present regardless.
            batch_size: Stored on the base class; unused here, since the
                splits are handed over as whole arrays.
            val_split: Fraction held out for validation when loading fresh
                (no effect when x_train etc. are given).
            random_state: Seed for the train/val shuffle.
            device: Stored on the base class; the arrays stay on the CPU and
                the ModelModule moves them.
            x_train, y_train, x_val, y_val, x_test, y_test: Already-loaded and split data.
        """
        super().__init__(data_dir or DEFAULT_DATA_DIR, from_cache, batch_size, device)

        self.use_onehot_encoder = False  # no classes to one-hot; kept for interface familiarity
        self.val_split = val_split
        self.random_state = random_state

        provided = (x_train, y_train, x_val, y_val, x_test, y_test)
        if any(p is not None for p in provided) and not all(p is not None for p in provided):
            raise ValueError(
                "Pass all six of x_train/y_train/x_val/y_val/x_test/y_test, or none of them."
            )
        self._provided_splits = provided if provided[0] is not None else None

        self.setup()

    @property
    def classes(self) -> Dict[int, str]:
        """Unused -- there are no classes to condition on for a continuous
        target. Present only to satisfy DataModule's abstract interface."""
        return {0: "value"}

    @property
    def num_classes(self) -> int:
        return 1

    @property
    def dataset_name(self) -> str:
        return "california_housing"

    def setup(self) -> None:
        """Load California Housing, then carve validation out of train.

        Skipped entirely if train/val/test arrays were passed to __init__ --
        those are used directly instead, with no download or re-split.
        """
        if self._provided_splits is not None:
            x_train, y_train, x_val, y_val, x_test, y_test = self._provided_splits
        else:
            x_all, y_all = self._load_data(self.data_dir)
            x_train, y_train, x_temp, y_temp = self._split(x_all, y_all, self.val_split * 2)
            x_val, y_val, x_test, y_test = self._split(x_temp, y_temp, 0.5)

        self.data_train = self._transform(x_train, y_train)
        self.data_val = self._transform(x_val, y_val)
        self.data_test = self._transform(x_test, y_test)

    def _load_data(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """Fetch California Housing as raw float64 arrays.

        No transform is passed: standardization belongs in ``_transform``,
        so that this returns the raw feature/target scale.
        """
        data = fetch_california_housing(data_home=str(filepath))
        return data.data, data.target

    def _split(self, x, y, split):
        """Shuffle, then take the last ``split`` fraction as the held-out set."""
        rng = np.random.default_rng(self.random_state)
        order = rng.permutation(len(x))

        cut = len(x) - int(round(len(x) * split))
        keep, held_out = order[:cut], order[cut:]

        return x[keep], y[keep], x[held_out], y[held_out]

    def _transform(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        """Standardize features and target with the fixed dataset-level constants."""
        x = (np.asarray(x, dtype=np.float64) - CALIFORNIA_X_MEAN) / CALIFORNIA_X_STD
        y = (np.asarray(y, dtype=np.float64).reshape(-1) - CALIFORNIA_Y_MEAN) / CALIFORNIA_Y_STD

        return x.astype(np.float32), y.astype(np.float32)

    @staticmethod
    def inverse_transform_y(y_standardized):
        """Standardized target back to California Housing's original $100k units."""
        return np.asarray(y_standardized) * CALIFORNIA_Y_STD + CALIFORNIA_Y_MEAN

    def print_partition_summary(self) -> None:
        """Print the number of samples in each split."""
        for name in ["train", "val", "test"]:
            x, y = getattr(self, f"data_{name}")
            print(f"{name:5s} x={x.shape} y={y.shape}")

    def _default_joblib_path(self) -> Path:
        return (self.data_dir / f"{self.dataset_name}_data_module").with_suffix(".joblib")

    def to_joblib(self, path: Optional[str] = None) -> None:
        path = Path(path or self._default_joblib_path())
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    def from_joblib(self, path: Optional[str] = None) -> Any:
        return joblib.load(Path(path or self._default_joblib_path()))
