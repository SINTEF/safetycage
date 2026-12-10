import numpy as np
from scipy.stats import norm

from safetycage.methods.spardacus import SPARDACUS
from safetycage.safetycage import SafetyCage


class SpardacusRegressor(SafetyCage):
    """
    Likelihood-ratio failure detector for regression, in a SPARDA-projected scalar subspace.

    A sibling of SPARDACUS for models with no classes to condition on
    (regression, forecasting). It fits one global "low-error vs. high-error"
    contrast instead of per-class contrasts: samples with the smallest and
    largest absolute residuals on the training split define the two groups,
    ``SPARDACUS.fastSPARDA`` finds the direction in a chosen layer's
    activations that best separates them, and a Gaussian is fit to each
    group's projected values. New samples are scored by the log-likelihood
    ratio between the two densities -- how much more "high-error" a sample's
    projection looks than "low-error".

    This is the smallest useful slice of a larger design, not the final
    word on it -- see docs/design/spardacus-regressor.md for the
    investigation this implements, including two things worth knowing before
    relying on it:

    - **Stability**: across resampled fits of the same dataset/architecture,
      AUROC for this detector varied from ~0.73 down to ~0.48 (chance).
      A follow-up probe ruled out ``fastSPARDA``'s own optimizer as the
      cause (identical re-fits on identical data gave identical results) --
      the instability is genuine sensitivity to which fit split you draw,
      not noise in how the projection is found. Treat a single fit's score
      with more caution than you would MSP's or SPARDACUS's.
    - **Baselines**: on the larger of the two datasets probed, a two-line
      heteroscedastic-sigma model (predict mean and log-variance, use sigma
      as the score) beat this detector consistently. This is not yet shown
      to be the best tool for the job -- it's shown to implement the
      likelihood-ratio idea from the investigation.

    Density is Gaussian only for now (KDE/GMM gave a small, inconsistent
    edge in the investigation and aren't exposed here -- see the design
    doc's roadmap). ``save_cage``/``load_cage`` are not overridden: the base
    class implementation only persists ``self.threshold``, so it will not
    round-trip the fitted projection or densities.

    Attributes:
        model_module: Reference to model module object for making predictions.
        data_module: Reference to data module object for handling data.
        layer (str): Which of ``model_module.selected_layers`` to project.
        low_q (float): Fraction of the fit split (by |residual|) forming the
            low-error reference group (default: 0.5).
        high_q (float): Fraction of the fit split (by |residual|) forming the
            high-error group -- this is also the FailureSpec: a sample fails
            if its |residual| meets this same cutoff (default: 0.2).
    """

    def __init__(self, model_module, data_module, **kwargs):
        """
        Initialize the SpardacusRegressor safety cage.

        Args:
            model_module: Reference to model module object for making predictions.
            data_module: Reference to data module object for handling data.
            layer (str): Required. One of ``model_module.selected_layers`` --
                the activation SPARDA projects.
            low_q (float): Low-error group quantile cutoff (default: 0.5).
            high_q (float): High-error group / FailureSpec quantile cutoff (default: 0.2).
            **kwargs: Additional keyword arguments.
        """
        super(SpardacusRegressor, self).__init__(model_module, data_module, **kwargs)
        self.leq = False  # higher LLR = looks more like the high-error group

        self.layer = kwargs.get("layer")
        if self.layer is None:
            raise ValueError("SpardacusRegressor requires layer=<name>, one of model_module.selected_layers.")
        if self.layer not in model_module.selected_layers:
            raise ValueError(
                f"layer={self.layer!r} is not in model_module.selected_layers={model_module.selected_layers!r}"
            )

        self.low_q = kwargs.get("low_q", 0.5)
        self.high_q = kwargs.get("high_q", 0.2)

        self.beta_ = None
        self.wasserstein_ = None
        self.density_low_ = None
        self.density_high_ = None
        self._residual_cutoff = None

    @property
    def name(self):
        """Return the name of the safety cage method."""
        return "SpardacusRegressor"

    def fit(
        self,
        x=None,
        y=None,
        y_pred=None,
        find_threshold=False,
        metric_fn=None,
        x_val=None,
        y_val=None,
        search="uniform",
        num_thresholds=1000,
        greater_is_better=True,
    ) -> None:
        """
        Fit the SPARDA projection and the two group densities.

        Splits the training split into a low-error and a high-error group by
        |residual| quantile, finds the direction in ``layer``'s activations
        that best separates them (``SPARDACUS.fastSPARDA``, reused
        unchanged), and fits a 1-D Gaussian to each group's projected values.

        Args:
            x: Input data. If None, loaded from the data module.
            y: Ground-truth targets. If None, loaded from the data module.
            y_pred: Model predictions. If None, computed using the model module.
            find_threshold (bool, optional): If True, also choose ``self.threshold``
                on validation data after fitting -- see ``fit_threshold`` below
                for what the remaining keyword arguments do. (default: False)
            metric_fn (callable, optional): Metric to maximize (default: MCC).
            x_val: Validation inputs. If None, loaded from the data module.
            y_val: Validation targets. If None, loaded from the data module.
            search (str, optional): Threshold sweep strategy (default: "uniform").
            num_thresholds (int, optional): Number of candidate thresholds (default: 1000).
            greater_is_better (bool, optional): Whether greater metric values are better (default: True).

        Raises:
            ValueError: If the low-error or high-error group has fewer than 2 samples.
        """
        if x is None:
            x, y = self.data_module.data_train
        if y is None:
            _, y = self.data_module.data_train
        if y_pred is None:
            y_pred = self.model_module._get_predictions(x)

        residuals = np.abs(np.asarray(y_pred, dtype=np.float64) - np.asarray(y, dtype=np.float64))
        low_cut = np.quantile(residuals, self.low_q)
        high_cut = np.quantile(residuals, 1 - self.high_q)
        low_err = residuals <= low_cut
        high_err = residuals >= high_cut

        if low_err.sum() < 2 or high_err.sum() < 2:
            raise ValueError(
                f"Not enough samples in the low-error ({int(low_err.sum())}) or "
                f"high-error ({int(high_err.sum())}) group to fit a SPARDA "
                "projection. Provide more training data or adjust low_q/high_q."
            )

        activations = np.asarray(self.model_module._get_activations(x)[self.layer], dtype=np.float64)

        self.beta_, self.wasserstein_, _, _ = SPARDACUS.fastSPARDA(activations[low_err], activations[high_err])

        z = activations @ self.beta_
        self.density_low_ = _GaussianDensity1D().fit(z[low_err])
        self.density_high_ = _GaussianDensity1D().fit(z[high_err])
        self._residual_cutoff = high_cut

        if find_threshold:
            self.fit_threshold(
                metric_fn=metric_fn,
                x_val=x_val,
                y_val=y_val,
                search=search,
                num_thresholds=num_thresholds,
                greater_is_better=greater_is_better,
            )

    def predict(self, x, y) -> np.ndarray:
        """
        Compute the log-likelihood-ratio score for input samples.

        Args:
            x: Input data.
            y: Unused. Included for API consistency (the score depends only
                on ``x``'s activations, not on predictions or targets).

        Returns:
            numpy.ndarray: LLR scores; higher means more likely a failure.
        """
        return self._compute_statistics(x, y)

    def _compute_statistics(self, x, y):
        """
        Project x's activations and score by log p(high-error) - log p(low-error).

        Args:
            x: Input data samples.
            y: Unused.

        Returns:
            numpy.ndarray: Per-sample LLR scores.
        """
        if self.beta_ is None:
            raise ValueError("SpardacusRegressor has not been trained. Call fit() first.")

        activations = np.asarray(self.model_module._get_activations(x)[self.layer], dtype=np.float64)
        z = activations @ self.beta_
        return self.density_high_.score_samples(z) - self.density_low_.score_samples(z)

    def fit_threshold(
        self,
        metric_fn=None,
        x_val=None,
        y_val=None,
        search="uniform",
        num_thresholds=1000,
        greater_is_better=True,
    ) -> dict:
        """
        Choose ``self.threshold`` by maximizing ``metric_fn`` on validation data.

        Overrides ``SafetyCage.fit_threshold``: the base implementation labels
        "incorrect" as ``y_pred != y_val``, an exact-match check that only
        makes sense for classification. Here a sample "fails" the same way
        fit()'s groups were defined -- |residual| at or beyond the cutoff
        learned from the training split (the FailureSpec; see
        docs/design/spardacus-regressor.md).

        Args:
            metric_fn (callable, optional): Metric to maximize (default: MCC).
            x_val: Validation inputs. If None, loaded from the data module.
            y_val: Validation targets. If None, loaded from the data module.
            search (str, optional): Threshold sweep strategy (default: "uniform").
            num_thresholds (int, optional): Number of candidate thresholds (default: 1000).
            greater_is_better (bool, optional): Whether greater metric values are better (default: True).

        Returns:
            dict: The result of ``find_best_threshold`` -- ``threshold_opt``,
                ``metric_max``, ``thresholds``, ``metrics``.
        """
        if self.beta_ is None:
            raise ValueError("SpardacusRegressor has not been trained. Call fit() first.")

        if metric_fn is None:
            from safetycage.utils.metrics import MCC
            metric_fn = MCC

        if x_val is None or y_val is None:
            x_val, y_val = self.data_module.data_val

        y_pred_val = self.model_module._get_predictions(x_val)
        residual_val = np.abs(np.asarray(y_pred_val, dtype=np.float64) - np.asarray(y_val, dtype=np.float64))
        failed_val = (residual_val >= self._residual_cutoff).astype(int)

        statistics_val = self.predict(x_val, y_pred_val)
        result = self.find_best_threshold(
            y_true=failed_val,
            y_probs=statistics_val,
            metric_fn=metric_fn,
            search=search,
            num_thresholds=num_thresholds,
            greater_is_better=greater_is_better,
        )
        self.threshold = result["threshold_opt"]
        return result


class _GaussianDensity1D:
    """1-D Gaussian density over the SPARDA-projected scalar.

    Investigation (docs/design/spardacus-regressor.md) found KDE/GMM give a
    small, inconsistent edge over Gaussian at this dimensionality -- not
    exposed as an option yet; the roadmap's smallest first increment is
    Gaussian-only.
    """

    def fit(self, z):
        self.mean_ = float(np.mean(z))
        self.std_ = max(float(np.std(z)), 1e-6)
        return self

    def score_samples(self, z):
        return norm.logpdf(z, loc=self.mean_, scale=self.std_)


if __name__ == "__main__":
    SpardacusRegressor(None, None, layer="dummy")
