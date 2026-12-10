"""Unit tests for SafetyCage.eval() and SafetyCage.summary().

Uses a minimal concrete SafetyCage subclass with fully-controlled statistics
(no real training/model), so the record's numbers are hand-checkable rather
than depending on a fitted model's actual predictions.
"""
import json

import numpy as np
import pytest

from safetycage.safetycage import SafetyCage


class FakeModelModule:
    """Returns a fixed set of predictions regardless of x."""

    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def _get_predictions(self, x):
        return self.predictions


class FakeDataModule:
    def __init__(self, x_test, y_test, num_classes=2):
        self._data_test = (x_test, y_test)
        self.num_classes = num_classes
        self.classes = {i: str(i) for i in range(num_classes)}

    @property
    def data_test(self):
        return self._data_test


class FakeCage(SafetyCage):
    """A cage whose predict() returns caller-supplied statistics verbatim."""

    def __init__(self, model_module, data_module, statistics, **kwargs):
        super().__init__(model_module, data_module, **kwargs)
        self.leq = True
        self._statistics = np.asarray(statistics, dtype=float)

    @property
    def name(self):
        return "Fake"

    def fit(self, **kwargs):
        pass

    def predict(self, x, y):
        return self._statistics

    def _compute_statistics(self, x, y):
        return self._statistics


# 8 samples. incorrect = y_pred != y_true -> indices {2, 3, 7} (3 errors).
Y_TRUE = np.array([0, 1, 0, 1, 0, 1, 0, 1])
Y_PRED = np.array([0, 1, 1, 0, 0, 1, 0, 0])
# leq=True cage flags statistic <= threshold. threshold=0.3 flags {2, 3} only
# (2 of the 3 errors) -- catches most, misses one, flags nothing correct.
STATISTICS = np.array([0.9, 0.8, 0.2, 0.25, 0.85, 0.7, 0.75, 0.6])
THRESHOLD = 0.3


@pytest.fixture
def fake_cage():
    model_module = FakeModelModule(Y_PRED)
    data_module = FakeDataModule(np.arange(8), Y_TRUE)
    cage = FakeCage(model_module, data_module, statistics=STATISTICS)
    cage.threshold = THRESHOLD
    return cage


class TestEval:
    def test_eval_defaults_to_data_module_test_split(self, fake_cage):
        record = fake_cage.eval()

        assert record["test_samples"] == 8

    def test_eval_reports_method_name(self, fake_cage):
        record = fake_cage.eval()

        assert record["method"] == "FakeCage"

    def test_eval_reports_threshold(self, fake_cage):
        record = fake_cage.eval()

        assert record["threshold"] == pytest.approx(THRESHOLD)

    def test_eval_counts_errors_and_flags(self, fake_cage):
        record = fake_cage.eval()

        assert record["total_errors"] == 3
        assert record["flagged"] == 2
        assert record["errors_caught"] == 2
        assert record["errors_missed"] == 1
        assert record["coverage"] == pytest.approx(6 / 8)

    def test_eval_no_cage_accuracy_is_baseline_accuracy(self, fake_cage):
        record = fake_cage.eval()

        assert record["no_cage_accuracy"] == pytest.approx(5 / 8)

    def test_eval_cage_kept_accuracy_improves_over_baseline(self, fake_cage):
        record = fake_cage.eval()

        # Kept subset drops both caught errors, keeps the missed one: 5/6.
        assert record["cage_kept_accuracy"] == pytest.approx(5 / 6)

    def test_eval_with_review_accuracy_corrects_caught_errors(self, fake_cage):
        record = fake_cage.eval()

        # Only the missed error remains after correcting caught ones: 7/8.
        assert record["with_review_accuracy"] == pytest.approx(7 / 8)

    def test_eval_gain_per_review_normalizes_by_flagged_fraction(self, fake_cage):
        record = fake_cage.eval()

        # (7/8 - 5/8) / (2/8) == 1.0
        assert record["gain_per_review_accuracy"] == pytest.approx(1.0)

    def test_eval_auroc_is_a_finite_probability(self, fake_cage):
        record = fake_cage.eval()

        assert 0.0 <= record["auroc"] <= 1.0

    def test_eval_accepts_explicit_x_y(self, fake_cage):
        record = fake_cage.eval(x=np.arange(8), y=Y_TRUE)

        assert record["test_samples"] == 8

    def test_eval_drops_nan_statistic_rows(self):
        statistics = STATISTICS.copy()
        statistics[0] = np.nan
        model_module = FakeModelModule(Y_PRED)
        data_module = FakeDataModule(np.arange(8), Y_TRUE)
        cage = FakeCage(model_module, data_module, statistics=statistics)
        cage.threshold = THRESHOLD

        record = cage.eval()

        assert record["test_samples"] == 7

    def test_eval_gain_per_review_nan_when_nothing_flagged(self, fake_cage):
        fake_cage.threshold = -1.0  # below every statistic -> nothing flagged

        record = fake_cage.eval()

        assert record["flagged"] == 0
        assert np.isnan(record["gain_per_review_accuracy"])

    def test_eval_cage_kept_falls_back_to_no_cage_when_everything_flagged(self, fake_cage):
        fake_cage.threshold = 1.0  # above every statistic -> everything flagged

        record = fake_cage.eval()

        assert record["flagged"] == 8
        assert record["coverage"] == 0.0
        assert record["cage_kept_accuracy"] == record["no_cage_accuracy"]

    def test_eval_raises_if_only_x_is_given(self, fake_cage):
        with pytest.raises(ValueError, match="both.*x.*y|x.*y.*both"):
            fake_cage.eval(x=np.arange(8))

    def test_eval_raises_if_only_y_is_given(self, fake_cage):
        with pytest.raises(ValueError, match="both.*x.*y|x.*y.*both"):
            fake_cage.eval(y=Y_TRUE)

    def test_eval_custom_metric_fn_is_used(self, fake_cage):
        def constant_metrics(y_true, y_pred):
            return {"always_one": 1.0}

        record = fake_cage.eval(metric_fn=constant_metrics)

        assert record["no_cage_always_one"] == 1.0
        assert "no_cage_accuracy" not in record

    def test_eval_custom_is_incorrect_fn_is_used(self, fake_cage):
        record = fake_cage.eval(is_incorrect_fn=lambda y, y_pred: np.ones_like(y))

        assert record["total_errors"] == 8

    def test_eval_record_is_json_serializable(self, fake_cage):
        record = fake_cage.eval()

        json.dumps(record)  # must not raise (e.g. on stray numpy int64/float64)


class TestSummary:
    def test_summary_returns_and_prints_text(self, fake_cage, capsys):
        record = fake_cage.eval()

        text = fake_cage.summary(record)

        assert isinstance(text, str)
        assert capsys.readouterr().out.strip() == text.strip()

    def test_summary_mentions_auroc_and_threshold(self, fake_cage):
        record = fake_cage.eval()

        text = fake_cage.summary(record)

        assert "AUROC" in text
        assert "threshold" in text

    def test_summary_includes_every_no_cage_metric_generically(self, fake_cage):
        def two_metrics(y_true, y_pred):
            return {"widgets": 3.0, "gadgets": 4.0}

        record = fake_cage.eval(metric_fn=two_metrics)
        text = fake_cage.summary(record)

        assert "widgets" in text
        assert "gadgets" in text

    def test_summary_save_requires_example(self, fake_cage):
        record = fake_cage.eval()

        with pytest.raises(ValueError, match="example"):
            fake_cage.summary(record, save=True)

    def test_summary_save_upserts_into_results_json(self, fake_cage, tmp_path):
        record = fake_cage.eval()
        path = tmp_path / "results.json"

        fake_cage.summary(record, save=True, example="synthetic", path=path)

        records = json.loads(path.read_text())
        assert len(records) == 1
        assert records[0]["example"] == "synthetic"
        assert records[0]["method"] == "FakeCage"
        assert records[0]["threshold"] == pytest.approx(THRESHOLD)
