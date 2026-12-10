from typing import Optional
import warnings
from abc import ABC, abstractmethod
import numpy as np
import joblib
from pathlib import Path
from safetycage.modelmodule import ModelModule
from safetycage.datamodule import DataModule
from safetycage.utils.metrics import calculate_confusion_rates, recall, specificity, MCC, classifier_metrics
from safetycage.utils.results import flatten_metrics, save_result as _save_result, default_examples_results_path
class SafetyCage(ABC):
    """
    Abstract base class for safety cage methods.

    A safety cage detects misclassification in classification tasks. Safety cage methods
    evaluate predictive models by computing statistics that indicate whether a sample is 
    likely to be misclassified and comparing to some optimal threshold. 
    Concrete base classes define how these statistics are computed, how predictions are 
    evaluated, and how to find the optimal threshold.

    Subclasses must implement training, prediction, and the method to compute the statistic.
    Implementations on how to flag misclassifications, find the best threshold, and save/load the 
    safetycage are provided for simplicity, but should be overridden if they do not meet the requirements
    of the specific safety cage method.

    Attributes:
        model_module: Reference to model module object for making predictions.
        data_module: Reference to data module object for handling data.
        num_classes (int): Number of classes. Retrieved from the data module.
        selected_classes (list): List of classes. Retrieved from the data module.
        threshold (float): Threshold statistic value used for flagging misclassifications.
        layer_params (dict, optional): Dictionary to store parameters for specific layers, if needed by 
            safety cage.
        leq (bool, optional): If True, samples with statistic less than or equal to the threshold are flagged as 
            misclassified. Only required if the default flag method is used.
    """

    def __init__(
        self,
        model_module: ModelModule,
        data_module: DataModule,
        **kwargs
        ) -> None:
        """
        Initialize the safety cage.

        Stores references to the model and data modules and initializes shared attributes 
        used across all safety cage methods.

        Args:
            model_module: Model module used for predictions and activations.
            data_module: Data module providing datasets and class information.
        """

        self.model_module = model_module
        self.data_module = data_module
        
        self.num_classes = data_module.num_classes
        self.selected_classes = data_module.classes
        
        self.threshold = None
        
    #Train the parameters of the specified SafetyCage
    @abstractmethod
    def fit(self) -> None:
        """
        Train the safety cage.

        Learns parameters from training data that are later used to evaluate
        whether predictions are reliable.

        Returns:
            None
        """
        pass
    
    #Apply the SafetyCage on unseen test samples
    @abstractmethod
    def predict(self, x, y) -> Optional[np.ndarray]:
        """
        Evaluate input samples using the trained safety cage.

        Computes statistics that indicate how likely each prediction is a misclassification.

        Args:
            x: Input data samples
            y: True labels

        Returns:
            numpy.ndarray: Computed statistics for each sample
        """
        pass

    #Compute the statistics to evaluate whether each test sample is wrongly predicted
    @abstractmethod
    def _compute_statistics(self, x, y):
        """
        Compute per-sample statistics used to evaluate prediction reliability.

        Args:
            x: Input data samples
            y: True labels

        Returns:
            numpy.ndarray: Per-sample statistics
        """
        pass

    #Flag predictions as being correct (0) or wrong (1)
    def flag(self, statistics: float | np.ndarray, threshold: float | None = None) -> float | np.ndarray:
        """
        Flag samples with probability less than or equal (safetycage.leq = True) to threshold as incorrect
        or probability more than or equal (safetycage.leq = False) to threshold as incorrect.
        
        This method identifies samples where the maximum/minimum probability is below/above a
        specified threshold (threshold), marking them as potentially incorrect classifications.

        If some statistics are np.NaN values (as a result of unreliable_classes), the corresponding flag
        will be set to np.NaN as well.

        *Requires safetycage.leq to be defined, not None.*

        Args:
            statistics (numpy.ndarray): Array of probability values to evaluate
            threshold (float): Threshold value for flagging samples (0 to 1)
        Returns:
            numpy.ndarray: Boolean array where True indicates probabilities below/above the threshold
                depending on safetycage.leq. There are NaN values given for when the statistic is NaN.
        """
        if self.leq is None:
            raise ValueError("safetycage.leq is not defined. Define safetycage.leq to use the default flag method.")

        # Check priority of threshold parameter
        if threshold is None:
            # If not provided as input, try to use self.threshold
            if hasattr(self, 'threshold') and self.threshold is not None:
                threshold = self.threshold
            else:
                # If neither source is available, raise an error
                raise ValueError("Missing threshold parameter: must be provided as input or set as class attribute")

        if self.leq:
            flags = statistics <= threshold
        elif not self.leq and self.leq is not None:
            flags = statistics >= threshold

        return flags

    def find_best_threshold(self, y_true, y_probs, metric_fn, greater_is_better=True, num_thresholds=1000, search="uniform") -> float | np.ndarray:
        """
        Find the optimal threshold for flagging samples by calling self.flag().

        Evaluates thresholds t (from 1000 samples between min to max) and selects the one that maximizes 
        the given metric.

        Args:
            y_true (numpy.ndarray): Ground-truth misclassification labels
            y_probs (numpy.ndarray): Computed statistics or probabilities
            metric_fn (callable): Function to evaluate performance
            greater_is_better (bool, optional): Whether greater metric values are better (default: True)

        Returns:
            dict: Dictionary containing the optimal threshold and the corresponding best metric value
        """
        if search == "uniform":
            thresholds = np.linspace(min(y_probs), max(y_probs), num=num_thresholds)
        elif search == "log":
            thresholds = np.logspace(np.log10(max(1e-8, min(y_probs))), np.log10(max(y_probs)), num=num_thresholds)
        else:
            raise ValueError(f"Invalid search method: {search}. Use 'linear' or 'log'.")
        metrics = []
        for t in thresholds:

            flag = self.flag(y_probs, t)

            # Flag is true when misclassification occurs
            tps = np.sum(flag & y_true)
            fps = np.sum(flag & (1 - y_true))
            
            total_pos = y_true.sum()
            total_neg = y_true.size - total_pos
            
            fns = total_pos - tps
            tns = total_neg - fps
            
            metric = metric_fn(TP=tps, TN=tns, FP=fps, FN=fns)
            metrics.append(metric)

        optimal_metric_index = np.argmax(metrics) if greater_is_better else np.argmin(metrics)
        best_threshold = float(thresholds[optimal_metric_index])
        best_metric = float(metrics[optimal_metric_index])
        
        return {
            "threshold_opt": best_threshold,
            "metric_max": best_metric,
            "thresholds": thresholds,
            "metrics": metrics,
        }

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

        Runs the predict -> find_best_threshold pipeline every example notebook
        otherwise writes by hand: get the model's predictions on the validation
        split, compute per-sample statistics with this (already-fitted) cage,
        sweep thresholds, and keep the best one. Subclasses call this from the
        end of their own ``fit()`` when asked to auto-select a threshold --
        it's deliberately kept separate from ``fit()`` itself so it can also be
        called on its own, or against a caller-supplied validation split.

        Uses validation data rather than the training split ``fit()`` learns
        the statistic from: picking a threshold on the same data used to fit
        the statistic would overstate how well that threshold generalizes.

        Args:
            metric_fn (callable, optional): Metric to maximize (default: MCC).
            x_val: Validation inputs. If None, loaded from ``self.data_module.data_val``.
            y_val: Validation labels. If None, loaded from ``self.data_module.data_val``.
            search (str, optional): Threshold sweep strategy, "uniform" or "log" (default: "uniform").
            num_thresholds (int, optional): Number of candidate thresholds to sweep (default: 1000).
            greater_is_better (bool, optional): Whether greater metric values are better (default: True).

        Returns:
            dict: The result of ``find_best_threshold`` -- ``threshold_opt``,
                ``metric_max``, ``thresholds``, ``metrics``.
        """
        if metric_fn is None:
            metric_fn = MCC

        if x_val is None or y_val is None:
            x_val, y_val = self.data_module.data_val

        y_pred_val = self.model_module._get_predictions(x_val)
        incorrect_val = (y_pred_val != y_val).astype(int)
        statistics_val = self.predict(x_val, y_pred_val)

        # No built-in method returns NaN statistics since 0.0.67 (SPARDACUS gives
        # unscorable samples the most suspicious p-value instead), but a custom
        # method might -- drop those samples before sweeping.
        if hasattr(self, "remove_nan_values"):
            statistics_val, incorrect_val = self.remove_nan_values(statistics_val, incorrect_val)

        result = self.find_best_threshold(
            y_true=incorrect_val,
            y_probs=statistics_val,
            metric_fn=metric_fn,
            search=search,
            num_thresholds=num_thresholds,
            greater_is_better=greater_is_better,
        )
        self.threshold = result["threshold_opt"]

        return result

    def roc_curve(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        Compute the ROC curve by sweeping self.flag() across every threshold.

        Going through self.flag() means this works whichever direction a method
        flags in, and for methods that override flag() entirely.

        Thresholds are the unique finite statistics, padded with -inf and +inf so
        the curve reaches both (0, 0) and (1, 1) either way round. NaN statistics
        stay in the data — they simply never compare true — but are not used as
        thresholds, since a comparison against NaN is always False and would add
        a spurious "nothing flagged" point.

        Args:
            y_true (numpy.ndarray): Ground-truth misclassification labels
            y_pred (numpy.ndarray): Computed statistics or probabilities

        Returns:
            dict: Dictionary containing
                - fpr (numpy.ndarray): False positive rates
                - tpr (numpy.ndarray): True positive rates
                - thresholds (numpy.ndarray): Threshold values used
        """

        y_pred = np.asarray(y_pred, dtype=float)

        finite = np.unique(y_pred[np.isfinite(y_pred)])
        thresholds = np.concatenate(([-np.inf], finite, [np.inf]))

        tpr_values = []
        fpr_values = []

        for threshold in thresholds:
            flags = self.flag(y_pred, threshold)
            confusion_rates = calculate_confusion_rates(y=y_true, y_pred=flags)

            tpr_values.append(recall(**confusion_rates))
            fpr_values.append(1.0 - specificity(**confusion_rates))

        return {
            "fpr": np.array(fpr_values),
            "tpr": np.array(tpr_values),
            "thresholds": thresholds,
        }

    def auroc(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute the area under the ROC curve produced by self.roc_curve().

        Args:
            y_true (numpy.ndarray): Ground-truth misclassification labels
            y_pred (numpy.ndarray): Computed statistics or probabilities

        Returns:
            float: The area under the ROC curve
        """

        curve = self.roc_curve(y_true, y_pred)

        # Integrate left to right: the sweep visits thresholds in either
        # direction depending on how the method flags, and np.trapezoid needs a
        # monotone x. Break ties by TPR so a vertical run ends on the top of the
        # step — ordering it arbitrarily makes the trapezoid cut the corner and
        # understates the area.
        order = np.lexsort((curve["tpr"], curve["fpr"]))
        auc_value = np.trapezoid(y=curve["tpr"][order], x=curve["fpr"][order])

        return float(auc_value)

    def eval(
        self,
        x=None,
        y=None,
        metric_fn=None,
        is_incorrect_fn=None,
    ) -> dict:
        """
        Evaluate the (already fitted, thresholded) cage on held-out data.

        Runs the predict -> flag -> compare pipeline every example notebook
        otherwise writes by hand: compute statistics, flag samples with
        ``self.flag`` (using ``self.threshold``), and compare three
        deployment scenarios against a "no cage" baseline -- "cage kept"
        (abstain on everything flagged), "with review" (an expert or a
        slower model corrects every flagged error), and "gain per review"
        (the with-review gain normalized by the fraction flagged, so methods
        that flag very different amounts are still comparable).

        Args:
            x: Inputs to evaluate. If None, loaded from ``self.data_module.data_test``.
            y: True labels/targets. If None, loaded from ``self.data_module.data_test``.
            metric_fn (callable, optional): ``(y_true, y_pred) -> dict`` scoring
                function applied to each of the three scenarios (default:
                ``classifier_metrics`` -- accuracy/precision/recall/f1/MCC).
                Pass a regression-shaped metric function (e.g. RMSE/MAE/R2)
                for regression cages.
            is_incorrect_fn (callable, optional): ``(y, y_pred) -> array``
                producing the ground-truth 0/1 "was this sample mispredicted"
                label used for AUROC and the caught/missed counts (default:
                ``y_pred != y``). Regression cages typically need a
                residual-cutoff-based override.

        Returns:
            dict: A flat record -- ``method``, ``threshold``, ``auroc``,
                sample/error/flag counts, and
                ``no_cage_*``/``cage_kept_*``/``with_review_*``/``gain_per_review_*``
                metrics -- ready to hand to ``summary()``.
        """
        if (x is None) != (y is None):
            raise ValueError("eval() requires both x and y, or neither (to default to data_module.data_test).")
        if x is None:
            x, y = self.data_module.data_test
        if metric_fn is None:
            metric_fn = classifier_metrics
        if is_incorrect_fn is None:
            is_incorrect_fn = lambda y, y_pred: (y_pred != y).astype(int)

        y = np.asarray(y)
        y_pred = np.asarray(self.model_module._get_predictions(x))
        statistics = np.asarray(self.predict(x, y_pred), dtype=float)

        # No built-in method returns NaN statistics since 0.0.67, but a custom
        # method might -- drop those samples before scoring, and say so, since
        # it shrinks test_samples.
        valid = ~np.isnan(statistics)
        if not valid.all():
            warnings.warn(
                f"{int((~valid).sum())} of {len(valid)} samples have NaN statistics and are "
                "left out of eval(); test_samples and all metrics cover the rest only."
            )
            y, y_pred, statistics = y[valid], y_pred[valid], statistics[valid]

        incorrect = np.asarray(is_incorrect_fn(y, y_pred))
        flagged = self.flag(statistics)
        auroc_value = self.auroc(y_true=incorrect, y_pred=statistics)

        caught_mask = flagged & (incorrect == 1)
        missed_mask = (~flagged) & (incorrect == 1)
        kept = ~flagged

        no_cage_metrics = metric_fn(y, y_pred)
        # Undefined if everything was flagged (0% coverage) -- fall back to
        # the no-cage baseline rather than scoring an empty subset.
        kept_metrics = metric_fn(y[kept], y_pred[kept]) if kept.any() else no_cage_metrics

        corrected = y_pred.copy()
        corrected[caught_mask] = y[caught_mask]
        corrected_metrics = metric_fn(y, corrected)

        # Points gained per fraction of the test set flagged (i.e. sent for
        # review) -- lets you compare methods that flag very different amounts.
        # Undefined (NaN) if nothing was flagged.
        flagged_fraction = flagged.mean()
        gain_per_review_metrics = {
            name: (corrected_metrics[name] - no_cage_metrics[name]) / flagged_fraction
            if flagged_fraction > 0 else float("nan")
            for name in no_cage_metrics
        }

        return {
            "method": type(self).__name__,
            "threshold": float(self.threshold),
            "auroc": float(auroc_value),
            "test_samples": int(len(y)),
            "total_errors": int(incorrect.sum()),
            "flagged": int(flagged.sum()),
            "errors_caught": int(caught_mask.sum()),
            "errors_missed": int(missed_mask.sum()),
            "coverage": float(kept.mean()),
            **flatten_metrics("no_cage", no_cage_metrics),
            **flatten_metrics("cage_kept", kept_metrics),
            **flatten_metrics("with_review", corrected_metrics),
            **flatten_metrics("gain_per_review", gain_per_review_metrics),
        }

    def summary(self, record: dict, save: bool = False, example: Optional[str] = None, path=None) -> str:
        """
        Format an ``eval()`` record into a human-readable comparison table.

        Reads the metric names to display generically off the record's
        ``no_cage_*`` keys, so the same table works whatever ``metric_fn``
        ``eval()`` was called with -- classification or regression.

        Args:
            record (dict): The dict returned by ``eval()``.
            save (bool, optional): If True, upsert this record into a
                results JSON file via ``save_result`` (default: False).
            example (str, optional): Dataset/pipeline name. Required when
                ``save=True`` -- ``eval()`` has no way to know it.
            path (str or Path, optional): Where to save when ``save=True``.
                Defaults to ``examples/results.json`` under this checkout's
                repository root.

        Returns:
            str: The formatted table (also printed).
        """
        metric_names = [key[len("no_cage_"):] for key in record if key.startswith("no_cage_")]

        lines = [
            f"  AUROC={record['auroc']:.4f}  threshold={record['threshold']:.4g}",
            f'  {"metric":<20}{"no-cage":>12}{"cage-kept":>12}{"with-review":>12}{"gain/review":>13}',
        ]
        for name in metric_names:
            lines.append(
                f'  {name:<20}{record[f"no_cage_{name}"]:>12.4f}'
                f'{record[f"cage_kept_{name}"]:>12.4f}'
                f'{record[f"with_review_{name}"]:>12.4f}'
                f'{record[f"gain_per_review_{name}"]:>13.4f}'
            )
        lines.append(
            f"  flagged={record['flagged']}/{record['test_samples']}"
            f"  errors caught={record['errors_caught']}/{record['total_errors']}"
            f"  errors missed={record['errors_missed']}/{record['total_errors']}"
            f"  coverage={record['coverage']:.2%}"
        )
        text = "\n".join(lines)
        print(text)

        if save:
            if example is None:
                raise ValueError("summary(save=True) requires example=<dataset/pipeline name>.")
            if path is None:
                path = default_examples_results_path()
            _save_result(path, example=example, **record)

        return text

    def save_cage(self, path):
        """Save trained cage parameters to a joblib file.

        Args:
            path (str or Path): File path to save to (should end in .joblib).

        Raises:
            ValueError: If the cage has not been trained (threshold not set).
        """
        if getattr(self, "threshold", None) is None:
            raise ValueError("Cannot save: cage has not been trained (threshold is not set).")

        parameters = {"threshold": self.threshold}

        if getattr(self, "layer_params", None) is not None:
            parameters["layer_params"] = self.layer_params

        if getattr(self, "unreliable_classes", None):
            parameters["unreliable_classes"] = self.unreliable_classes

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(parameters, path)
    
    @classmethod
    def load_cage(cls, path, model_module, data_module):
        """Load a trained cage from a saved file.

        Args:
            path (str or Path): Path to the saved .joblib file.
            model_module: The model module to use with the loaded cage.
            data_module: The data module to use with the loaded cage.

        Returns:
            An instance of the cage class with trained parameters restored.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"No saved cage found at {path}")

        parameters = joblib.load(path)

        instance = cls(model_module=model_module, data_module=data_module)
        instance.threshold = parameters["threshold"]

        if "layer_params" in parameters:
            instance.layer_params = parameters["layer_params"]

        if "unreliable_classes" in parameters:
            instance.unreliable_classes = parameters["unreliable_classes"]

        return instance
                
if __name__ == "__main__":
    SafetyCage(None, None, None)