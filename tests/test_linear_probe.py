"""Unit tests for LinearProbe.

Run with: uv run --with pytest --all-extras pytest tests/test_linear_probe.py -v
"""
import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")

from safetycage.methods.linear_probe import LinearProbe


class MockModelModule:
    """Minimal ModelModule stand-in: ``x`` indexes precomputed activations/predictions."""

    def __init__(self, activations, predictions, layers=("layer1",)):
        self.use_onehot_encoder = False
        self.selected_layers = list(layers)
        self._activations = activations
        self._predictions = predictions

    def _get_predictions(self, x):
        return self._predictions[x]

    def _get_activations(self, x):
        return {layer: self._activations[layer][x] for layer in self.selected_layers}


class MockDataModule:
    def __init__(self, x_train, y_train, num_classes):
        self._x_train, self._y_train, self._num_classes = x_train, y_train, num_classes

    @property
    def data_train(self):
        return self._x_train, self._y_train

    @property
    def classes(self):
        return {i: str(i) for i in range(self._num_classes)}

    @property
    def num_classes(self):
        return self._num_classes


def make_data(n_per_bucket=40, seed=0, two_layers=False):
    """Two classes; correct samples near 0, incorrect ones shifted, in every feature."""
    rng = np.random.RandomState(seed)
    acts1, acts2, y_true, preds = [], [], [], []
    for true_class in (0, 1):
        for pred_class, centre in [(true_class, 0.0), (1 - true_class, 3.0)]:
            for _ in range(n_per_bucket):
                acts1.append(rng.normal(centre, 1.0, size=6))
                acts2.append(rng.normal(centre, 1.0, size=(2, 2)))  # 2-D activations get flattened
                y_true.append(true_class)
                preds.append(pred_class)
    activations = {"layer1": np.array(acts1), "layer2": np.array(acts2)}
    layers = ("layer1", "layer2") if two_layers else ("layer1",)
    mm = MockModelModule(activations, np.array(preds), layers)
    x = np.arange(len(y_true))
    dm = MockDataModule(x, np.array(y_true), num_classes=2)
    return mm, dm, x, np.array(y_true), np.array(preds)


def test_scores_separate_right_from_wrong():
    mm, dm, x, y, preds = make_data()
    cage = LinearProbe(mm, dm)
    cage.fit()
    scores = cage.predict(x, y)
    assert scores.shape == (len(x),)
    assert np.all((scores >= 0) & (scores <= 1))
    wrong = preds != y
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(wrong, scores) > 0.95
    assert scores[wrong].mean() > scores[~wrong].mean()


def test_leq_is_false_and_flag_marks_high_scores():
    mm, dm, x, y, _ = make_data()
    cage = LinearProbe(mm, dm)
    cage.fit()
    assert cage.leq is False
    flags = cage.flag(np.array([0.1, 0.9]), threshold=0.5)
    assert list(flags) == [0, 1]


def test_multiple_layers_and_include_prediction():
    mm, dm, x, y, preds = make_data(two_layers=True)
    cage = LinearProbe(mm, dm, include_prediction=True, per_class=False)
    cage.fit()
    # 6 features + 4 flattened + 2 one-hot classes
    assert cage.layer_params["probe"].coef_.shape == (1, 12)
    wrong = preds != y
    scores = cage.predict(x, y)
    assert scores[wrong].mean() > scores[~wrong].mean()


def test_fit_on_explicit_data():
    mm, dm, x, y, _ = make_data()
    cage = LinearProbe(mm, dm)
    cage.fit(x=x[::2], y=y[::2])
    assert cage.layer_params["n_train"] == len(x[::2])


def test_needs_both_right_and_wrong_answers():
    mm, dm, x, y, preds = make_data()
    correct = np.where(preds == y)[0]
    cage = LinearProbe(mm, dm)
    with pytest.raises(ValueError, match="both correct and incorrect"):
        cage.fit(x=x[correct], y=y[correct])


def test_x_without_y_is_rejected():
    mm, dm, x, _, _ = make_data()
    with pytest.raises(ValueError, match="y must be given"):
        LinearProbe(mm, dm).fit(x=x)


def test_predict_before_fit_raises():
    mm, dm, x, y, _ = make_data()
    with pytest.raises(ValueError, match="not been fitted"):
        LinearProbe(mm, dm).predict(x, y)


def test_layer_mismatch_raises():
    mm, dm, x, y, _ = make_data(two_layers=True)
    cage = LinearProbe(mm, dm)
    cage.fit()
    mm.selected_layers = ["layer1"]
    with pytest.raises(ValueError, match="differ from"):
        cage.predict(x, y)


def test_invalid_C():
    mm, dm, *_ = make_data()
    with pytest.raises(ValueError, match="C must be"):
        LinearProbe(mm, dm, C=0)
    with pytest.raises(ValueError, match="C must be"):
        LinearProbe(mm, dm, C="big")


def test_auto_C_picks_from_candidates():
    mm, dm, x, y, _ = make_data()
    cage = LinearProbe(mm, dm, Cs=[0.01, 1.0], cv=3)
    cage.fit()
    assert cage.layer_params["probe"].C_[0] in (0.01, 1.0)
    fixed = LinearProbe(mm, dm, C=0.5)
    fixed.fit()
    assert fixed.layer_params["probe"].C == 0.5


def test_save_and_load_roundtrip(tmp_path):
    mm, dm, x, y, _ = make_data()
    cage = LinearProbe(mm, dm, include_prediction=True)
    cage.fit()
    cage.threshold = 0.5
    path = tmp_path / "probe.joblib"
    cage.save_cage(path)
    loaded = LinearProbe.load_cage(path, mm, dm)
    assert loaded.threshold == 0.5
    assert loaded.include_prediction is True
    np.testing.assert_allclose(loaded.predict(x, y), cage.predict(x, y))


def test_per_class_probes_and_fallback():
    mm, dm, x, y, preds = make_data()
    cage = LinearProbe(mm, dm)                      # per_class=True by default
    cage.fit()
    assert set(cage.layer_params["class_probes"]) == {0, 1}
    big = LinearProbe(mm, dm, minimum_sample_size=1000)   # no class is big enough -> global probe only
    big.fit()
    assert big.layer_params["class_probes"] == {}
    glob = LinearProbe(mm, dm, per_class=False)
    glob.fit()
    np.testing.assert_allclose(big.predict(x, y), glob.predict(x, y))


def test_per_class_beats_global_when_mistakes_depend_on_class():
    """Wrong answers sit on opposite sides for the two classes: one direction can't separate them."""
    rng = np.random.RandomState(1)
    acts, y_true, preds = [], [], []
    for pred_class, sign in [(0, 1.0), (1, -1.0)]:
        for is_wrong in (0, 1):
            for _ in range(60):
                acts.append(rng.normal(sign * (2.0 if is_wrong else -2.0), 1.0, size=3))
                preds.append(pred_class)
                y_true.append(pred_class if not is_wrong else 1 - pred_class)
    mm = MockModelModule({"layer1": np.array(acts)}, np.array(preds))
    x = np.arange(len(preds)); y = np.array(y_true); wrong = np.array(preds) != y
    dm = MockDataModule(x, y, 2)
    from sklearn.metrics import roc_auc_score
    per_class = LinearProbe(mm, dm); per_class.fit()
    one = LinearProbe(mm, dm, per_class=False); one.fit()
    assert roc_auc_score(wrong, per_class.predict(x, y)) > 0.9
    assert roc_auc_score(wrong, one.predict(x, y)) < 0.7
