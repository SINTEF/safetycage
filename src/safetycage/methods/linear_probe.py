import numpy as np

from safetycage.safetycage import SafetyCage


class LinearProbe(SafetyCage):
    """
    Linear-probe Safety Cage Method.

    The linear probe learns, directly from the model's own mistakes, whether a prediction
    is likely to be wrong. It follows the same data pipeline as SPARDACUS: the training
    samples are split into correctly and incorrectly classified ones, and the hidden-layer
    activations of the selected layers are read through the model module. A single
    logistic regression is then fitted on the activations (all selected layers concatenated,
    each feature standardised) to predict "this prediction is wrong".

    The statistic returned by ``predict`` is the probe's estimated probability that the
    prediction is wrong, so **higher values are more suspicious** (``leq = False``, as for
    DOCTOR).

    Like SPARDACUS, the samples are grouped by the class the model *predicted*, and by
    default one probe is fitted per predicted class (``per_class=True``). Unlike SPARDACUS,
    which learns one separating direction per class and layer and turns it into a p-value
    through density estimates, each probe uses all selected layers at once and its output is
    read directly as a probability. It is cheap to fit, but its probabilities are only as
    calibrated as the logistic regression; they are not p-values.

    Fit it on data the model was *not* trained on (for example a held-out validation split
    passed as the data module's ``data_train``): on the model's own training data there are
    usually too few, and too easy, mistakes to learn from.

    NOTE: This method needs hidden-layer activations (``_get_activations``) from the model
    module, so it only works for models that expose intermediate layers. Requires
    ``scikit-learn`` (``pip install safetycage[linearprobe]``).

    **Related work:**
        Learning a separate predictor of the model's errors from its internal features is
        also the idea behind e.g. ConfidNet (Corbière et al., 2019, "Addressing Failure
        Prediction by Learning Model Confidence").

    Attributes:
        model_module: Reference to model module object for making predictions.
        data_module: Reference to data module object for handling data.
        layer_params (dict): The fitted ``scaler`` and ``probe`` (scikit-learn objects),
            the ``layers`` used and the number of ``features`` per layer.
        C (float | "auto"): Inverse regularisation strength of the logistic regression. With
            "auto" (default), each probe picks its own C from ``Cs`` by ``cv``-fold
            cross-validation (scored by AUROC) on the fitting data only. Strong regularisation
            usually matters: with a few hundred mistakes and hundreds of features, an
            unregularised probe overfits.
        Cs (array-like): Candidate values of C for "auto". (default: 11 values from 1e-4 to 10)
        cv (int): Number of cross-validation folds for "auto". (default: 5)
        class_weight (str | dict | None): Passed to the logistic regression. "balanced"
            (default) gives the usually rare mistakes the same total weight as the
            correct predictions.
        include_prediction (bool): If True, a one-hot encoding of the predicted class is
            appended to the activations, so the probe can learn that some classes are
            more error-prone than others. Only useful with ``per_class=False``. (default: False)
        per_class (bool): If True (default), fit one probe per *predicted* class, grouping the
            samples exactly as SPARDACUS does. What a wrong answer looks like depends on the
            class it was confused with, so one direction per class works much better than a
            single direction for all classes. Classes with fewer than ``minimum_sample_size``
            correct or incorrect samples fall back to a probe fitted on all classes.
        minimum_sample_size (int): Minimum number of correct and of incorrect samples a class
            needs for its own probe. (default: 5)
        max_iter (int): Maximum number of solver iterations. (default: 2000)
        random_state (int | None): Seed for the solver. (default: 0)
    """

    def __init__(self, model_module, data_module, **kwargs):
        """
        Initialize the linear-probe safety cage.

        Args:
            model_module: Reference to the model module.
            data_module: Reference to the data module.
            C (float | "auto", optional): Inverse regularisation strength, or "auto" to
                choose it by cross-validation. (default: "auto")
            Cs (array-like, optional): Candidate C values for "auto".
            cv (int, optional): Cross-validation folds for "auto". (default: 5)
            class_weight (str | dict | None, optional): Class weights for the logistic
                regression. (default: "balanced")
            include_prediction (bool, optional): Append a one-hot predicted class to the
                features. (default: False)
            per_class (bool, optional): One probe per predicted class. (default: True)
            minimum_sample_size (int, optional): Minimum correct and incorrect samples
                for a per-class probe. (default: 5)
            max_iter (int, optional): Maximum solver iterations. (default: 2000)
            random_state (int | None, optional): Solver seed. (default: 0)
        """
        super(LinearProbe, self).__init__(model_module, data_module, **kwargs)
        self.leq = False
        self.classes = data_module.classes

        self.C = kwargs.get("C", "auto")
        if self.C != "auto" and (not isinstance(self.C, (int, float)) or self.C <= 0):
            raise ValueError(f"C must be 'auto' or a positive number. Provided: {self.C}")
        self.Cs = kwargs.get("Cs", np.logspace(-4, 1, 11))
        self.cv = kwargs.get("cv", 5)
        self.class_weight = kwargs.get("class_weight", "balanced")
        self.include_prediction = kwargs.get("include_prediction", False)
        self.max_iter = kwargs.get("max_iter", 2000)
        self.per_class = kwargs.get("per_class", True)
        self.minimum_sample_size = kwargs.get("minimum_sample_size", 5)
        if self.minimum_sample_size < 1:
            raise ValueError(f"minimum_sample_size must be at least 1. Provided: {self.minimum_sample_size}")
        self.random_state = kwargs.get("random_state", 0)

        self.layer_params = None

    @property
    def name(self):
        """Return the name of the safety cage method."""
        return "LinearProbe"

    # ------------------------------------------------------------------ features
    def _predicted_classes(self, y_pred) -> np.ndarray:
        y_pred = np.asarray(y_pred)
        if self.model_module.use_onehot_encoder or y_pred.ndim == 2:
            return np.argmax(y_pred, axis=1)
        return y_pred.astype(int)

    def _features(self, x, predicted_classes) -> np.ndarray:
        """Concatenate the selected layers' activations (flattened) into one matrix."""
        activations = self.model_module._get_activations(x)
        blocks = []
        for layer in self.model_module.selected_layers:
            a = np.asarray(activations[layer], dtype=np.float64)
            blocks.append(a.reshape(len(a), -1))
        if self.include_prediction:
            blocks.append(np.eye(self.num_classes)[predicted_classes])
        return np.hstack(blocks)

    # ------------------------------------------------------------------ fit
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
        Train the linear probe.

        Splits the samples into correctly and incorrectly classified ones (same as
        SPARDACUS), reads the selected layers' activations, and fits a standardised
        logistic regression that predicts "the model's prediction is wrong".

        Args:
            x: Input data. If None, the training data is loaded from the data module.
            y: True labels for x. Required when x is given.
            y_pred: Model predictions. If None, computed using the model module.
            find_threshold (bool, optional): If True, also choose ``self.threshold``
                on validation data after fitting -- see ``SafetyCage.fit_threshold``
                for what the remaining keyword arguments do. (default: False)
            metric_fn (callable, optional): Metric to maximize (default: MCC).
            x_val: Validation inputs. If None, loaded from the data module.
            y_val: Validation labels. If None, loaded from the data module.
            search (str, optional): Threshold sweep strategy (default: "uniform").
            num_thresholds (int, optional): Number of candidate thresholds (default: 1000).
            greater_is_better (bool, optional): Whether greater metric values are better (default: True).

        Raises:
            ValueError: If the training data contains no mistakes, or no correct predictions,
                since there is then nothing to tell apart.
        """
        try:
            from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
            from sklearn.preprocessing import StandardScaler
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("LinearProbe requires scikit-learn: pip install safetycage[linearprobe]") from e

        if x is None:
            x, y = self.data_module.data_train
        elif y is None:
            raise ValueError("y must be given together with x: the training labels belong to other samples.")
        if y_pred is None:
            y_pred = self.model_module._get_predictions(x)

        predicted_classes = self._predicted_classes(y_pred)
        true_classes = self._predicted_classes(y)
        wrong = (predicted_classes != true_classes).astype(int)

        n_wrong = int(wrong.sum())
        if n_wrong == 0 or n_wrong == len(wrong):
            raise ValueError(
                f"LinearProbe needs both correct and incorrect predictions to learn from; got "
                f"{n_wrong} incorrect out of {len(wrong)}. Fit it on data the model was not trained on."
            )

        features = self._features(x, predicted_classes)

        # silence scikit-learn 1.9's transition warnings without changing behaviour
        import inspect
        cv_params = inspect.signature(LogisticRegressionCV).parameters
        cv_extra = {k: v for k, v in [("l1_ratios", (0.0,)), ("use_legacy_attributes", True)] if k in cv_params}

        def fit_one(f, w):
            scaler = StandardScaler().fit(f)
            n_folds = min(self.cv, int(w.sum()), int(len(w) - w.sum()))
            if self.C == "auto" and n_folds >= 2:
                probe = LogisticRegressionCV(Cs=self.Cs, cv=n_folds, scoring="roc_auc",
                                             class_weight=self.class_weight, max_iter=self.max_iter,
                                             random_state=self.random_state, **cv_extra)
            else:
                probe = LogisticRegression(C=1.0 if self.C == "auto" else self.C, class_weight=self.class_weight,
                                           max_iter=self.max_iter, random_state=self.random_state)
            probe.fit(scaler.transform(f), w)
            return {"scaler": scaler, "probe": probe}

        # one probe on everything: used directly, or as the fallback for small classes
        global_probe = fit_one(features, wrong)
        class_probes = {}
        if self.per_class:
            for class_key in self.classes:
                m = predicted_classes == class_key
                n_bad = int(wrong[m].sum())
                if n_bad >= self.minimum_sample_size and m.sum() - n_bad >= self.minimum_sample_size:
                    class_probes[class_key] = fit_one(features[m], wrong[m])

        self.layer_params = {
            "scaler": global_probe["scaler"],
            "probe": global_probe["probe"],
            "class_probes": class_probes,
            "per_class": self.per_class,
            "layers": list(self.model_module.selected_layers),
            "include_prediction": self.include_prediction,
            "n_train": len(wrong),
            "n_train_incorrect": n_wrong,
        }

        if find_threshold:
            self.fit_threshold(
                metric_fn=metric_fn,
                x_val=x_val,
                y_val=y_val,
                search=search,
                num_thresholds=num_thresholds,
                greater_is_better=greater_is_better,
            )

    # ------------------------------------------------------------------ predict
    def predict(self, x, y) -> np.ndarray:
        """
        Estimated probability that each prediction is wrong (higher = more suspicious).

        Args:
            x: Input data samples.
            y: Labels; unused (the probe reads the model's own prediction). Kept for API
                consistency with the other methods.

        Returns:
            numpy.ndarray: One probability per sample, shape (num_samples,).
        """
        return self._compute_statistics(x, y)

    def _compute_statistics(self, x, y):
        """
        Compute the probe's probability of a wrong prediction for every sample.

        Args:
            x: Input data samples.
            y: Unused.

        Returns:
            numpy.ndarray: Probabilities with shape (num_samples,).
        """
        if self.layer_params is None:
            raise ValueError("LinearProbe has not been fitted. Call fit() first.")
        if list(self.model_module.selected_layers) != self.layer_params["layers"]:
            raise ValueError(
                f"The model module's selected_layers {list(self.model_module.selected_layers)} differ from "
                f"the layers the probe was fitted on {self.layer_params['layers']}."
            )
        predicted_classes = self._predicted_classes(self.model_module._get_predictions(x))
        features = self._features(x, predicted_classes)
        p = self.layer_params
        scores = p["probe"].predict_proba(p["scaler"].transform(features))[:, 1]
        for class_key, cp in p.get("class_probes", {}).items():
            m = predicted_classes == class_key
            if m.any():
                scores[m] = cp["probe"].predict_proba(cp["scaler"].transform(features[m]))[:, 1]
        return scores

    @classmethod
    def load_cage(cls, path, model_module, data_module, **kwargs):
        """Load a trained LinearProbe and restore its settings from the saved parameters.

        Args:
            path (str or Path): Path to the saved .joblib file.
            model_module: The model module to use with the loaded cage.
            data_module: The data module to use with the loaded cage.
            **kwargs: Passed to the constructor (e.g. ``C``), for reference only.

        Returns:
            LinearProbe: A cage with the fitted probe restored.
        """
        instance = super().load_cage(path, model_module, data_module)
        if instance.layer_params is not None:
            instance.include_prediction = instance.layer_params.get("include_prediction", False)
            instance.per_class = instance.layer_params.get("per_class", True)
        return instance
