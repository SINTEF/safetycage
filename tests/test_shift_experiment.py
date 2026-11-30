"""Tests for experiments/shift.py: per-group scoring, result storage and the sweep."""
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from experiments.shift import score_group, upsert_records, write_compare  # noqa: E402
from safetycage.safetycage import SafetyCage  # noqa: E402


class LowIsSuspicious:
    """Borrows SafetyCage's flag/roc_curve/auroc; low score = suspicious (leq=True)."""
    leq = True
    flag, roc_curve, auroc = SafetyCage.flag, SafetyCage.roc_curve, SafetyCage.auroc


class HighIsSuspicious(LowIsSuspicious):
    leq = False


class NoLeq:
    """Like SPARDACUS: no leq attribute, its own flag(); low score = suspicious."""
    roc_curve, auroc = SafetyCage.roc_curve, SafetyCage.auroc

    def flag(self, statistics, threshold=None):
        return np.asarray(statistics) <= threshold


LOW = LowIsSuspicious()
SCORES = np.array([0.1, 0.9, 0.2, 0.8, 0.7])


def test_score_group_counts():
    incorrect = np.array([1, 1, 0, 0, 0])
    flagged = np.array([1, 0, 1, 0, 0], bool)
    r = score_group(incorrect, flagged, SCORES, LOW)
    assert (r["TP"], r["FN"], r["FP"], r["TN"]) == (1, 1, 1, 2)
    assert r["n"] == 5
    assert r["recall"] == 0.5 and r["specificity"] == pytest.approx(2 / 3)
    assert r["precision"] == 0.5
    assert r["accuracy"] == pytest.approx(0.6) and r["flagged_share"] == pytest.approx(0.4)
    assert 0 <= r["AUROC"] <= 1 and isinstance(r["MCC"], float)


def test_score_group_auroc_follows_leq():
    incorrect = np.array([1, 0, 1, 0])
    scores = np.array([0.1, 0.9, 0.2, 0.8])  # wrong ones score low
    flagged = np.array([1, 0, 1, 0], bool)
    assert score_group(incorrect, flagged, scores, LOW)["AUROC"] == 1.0
    assert score_group(incorrect, flagged, scores, HighIsSuspicious())["AUROC"] == 0.0


def test_score_group_works_without_leq():
    incorrect = np.array([1, 0, 1, 0])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    flagged = np.array([1, 0, 1, 0], bool)
    assert score_group(incorrect, flagged, scores, NoLeq())["AUROC"] == 1.0


def test_score_group_all_wrong():
    r = score_group(np.ones(4, int), np.array([1, 1, 0, 0], bool), SCORES[:4], LOW)
    assert r["recall"] == 0.5 and r["TN"] == 0 and r["FP"] == 0 and r["accuracy"] == 0.0
    assert r["specificity"] is None and r["precision"] is None
    assert r["MCC"] is None and r["AUROC"] is None


def test_score_group_all_right():
    r = score_group(np.zeros(4, int), np.array([1, 0, 0, 0], bool), SCORES[:4], LOW)
    assert r["specificity"] == 0.75 and r["TP"] == 0 and r["FN"] == 0
    assert r["recall"] is None and r["MCC"] is None and r["AUROC"] is None


def test_score_group_values_are_json_types():
    r = score_group(np.array([1, 0, 1]), np.array([1, 0, 0], bool), SCORES[:3], LOW)
    json.dumps(r)  # numpy scalars would raise TypeError
    assert all(type(r[k]) is int for k in ("n", "TP", "FP", "FN", "TN"))


def test_upsert_replaces_same_key(tmp_path):
    path = tmp_path / "results.json"
    rec = dict(pipeline="cifar10", method="MSP", seed=0, group="clean", recall=0.1)
    other = {**rec, "group": "svhn"}
    upsert_records(path, [rec, other])
    upsert_records(path, [{**rec, "recall": 0.2}])
    rows = json.loads(path.read_text())
    assert len(rows) == 2
    assert rows[0]["group"] == "clean" and rows[0]["recall"] == 0.2


def test_write_compare_mean_std(tmp_path):
    records = [
        dict(pipeline="cifar10", method="MSP", seed=s, group="clean",
             recall=v, specificity=None, MCC=0.5, accuracy=0.7)
        for s, v in [(0, 0.4), (1, 0.6)]
    ]
    path = tmp_path / "compare.md"
    write_compare(records, path)
    text = path.read_text()
    assert "cifar10" in text and "MSP" in text
    assert "0.500 ± 0.141" in text  # recall over two seeds
    assert "n/a" in text  # specificity is None for every seed


# ---- the sweep, on a tiny stub pipeline (2-D blobs + logistic regression) ----

def _blobs(n_per_class=300, seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [3, 0], [0, 3]])
    x = np.concatenate([rng.normal(c, 1.2, (n_per_class, 2)) for c in centres]).astype(np.float32)
    y = np.repeat(np.arange(3), n_per_class)
    order = rng.permutation(len(y))
    return x[order], y[order]


def _stub_pipeline(device="cpu"):
    from sklearn.linear_model import LogisticRegression

    from safetycage.datamodules.array_datamodule import ArrayDataModule
    from safetycage.modelmodules.sklearn_modelmodule import SklearnModelModule

    x, y = _blobs()
    model = LogisticRegression().fit(x[:300], y[:300])
    data_module = ArrayDataModule(x[300:600], y[300:600], x[600:], y[600:], x[600:], y[600:])
    return SklearnModelModule(model), data_module


def _stub_groups(seed):
    x, y = _blobs(seed=1)
    far = np.random.default_rng(seed).normal(20, 1, (50, 2)).astype(np.float32)
    return {"clean": (x[:200], y[:200]), "svhn": (far, None)}


class BoomCage:
    def __init__(self, model_module, data_module, **kwargs):
        pass

    def fit(self, *args, **kwargs):
        raise RuntimeError("boom")


@pytest.fixture
def stub(monkeypatch, tmp_path):
    from experiments import registry, shift

    monkeypatch.setitem(registry.PIPELINES, "stub", _stub_pipeline)
    monkeypatch.setitem(registry.SAFETYCAGES, "boom", (BoomCage, {}))
    monkeypatch.setattr(shift, "shift_groups", _stub_groups)
    monkeypatch.setattr(shift, "RESULTS_PATH", tmp_path / "shift_results.json")
    monkeypatch.setattr(shift, "COMPARE_PATH", tmp_path / "shift_compare.md")
    monkeypatch.setattr(shift, "LOGS_DIR", tmp_path / "logs")
    return tmp_path


def test_run_shift_experiment_on_stub(stub):
    from experiments.shift import run_shift_experiment

    records = run_shift_experiment("stub", "msp", seed=0, groups=_stub_groups(0))
    assert {r["group"] for r in records} == {"clean", "svhn"}
    assert all(r["pipeline"] == "stub" and r["method"] == "MSP" and r["seed"] == 0 for r in records)
    clean = next(r for r in records if r["group"] == "clean")
    svhn = next(r for r in records if r["group"] == "svhn")
    assert clean["n"] == 200 and clean["specificity"] is not None
    assert svhn["n"] == 50 and svhn["TN"] == 0 and svhn["specificity"] is None
    assert svhn["accuracy"] == 0.0
    assert all(r["config"] == "" for r in records)
    json.dumps(records)


def test_failing_cage_is_skipped(stub):
    from experiments.shift import main

    main(["--pipeline", "stub", "--safetycage", "boom", "msp", "--seeds", "0", "1"])
    rows = json.loads((stub / "shift_results.json").read_text())
    assert {r["method"] for r in rows} == {"MSP"}
    assert {r["seed"] for r in rows} == {0, 1}
    assert "## stub" in (stub / "shift_compare.md").read_text()


def test_rerun_does_not_duplicate(stub):
    from experiments.shift import main

    main(["--pipeline", "stub", "--safetycage", "msp", "--seeds", "0"])
    main(["--pipeline", "stub", "--safetycage", "msp", "--seeds", "0"])
    rows = json.loads((stub / "shift_results.json").read_text())
    assert len(rows) == 2


def test_upsert_keeps_different_layers_and_config(tmp_path):
    path = tmp_path / "results.json"
    rec = dict(pipeline="convnext", method="MSP", layers=["hidden"], config="", seed=0, group="clean", recall=0.1)
    upsert_records(path, [rec, {**rec, "layers": ["features"]}, {**rec, "config": '{"C": 1.0}'}])
    assert len(json.loads(path.read_text())) == 3


def test_upsert_treats_missing_config_as_empty(tmp_path):
    path = tmp_path / "results.json"
    old = dict(pipeline="cifar10", method="MSP", layers=["fc2"], seed=0, group="clean", recall=0.1)
    upsert_records(path, [old])
    upsert_records(path, [{**old, "config": "", "recall": 0.2}])
    rows = json.loads(path.read_text())
    assert len(rows) == 1 and rows[0]["recall"] == 0.2


def test_write_compare_separates_layers_and_config(tmp_path):
    base = dict(pipeline="convnext", method="MSP", seed=0, group="clean", recall=0.5,
                specificity=0.5, MCC=0.5, accuracy=0.9)
    records = [{**base, "layers": ["hidden"], "config": ""},
               {**base, "layers": ["features"], "config": ""},
               {**base, "layers": ["hidden"], "config": '{"x": 1}'}]
    path = tmp_path / "compare.md"
    write_compare(records, path)
    header = next(line for line in path.read_text().splitlines() if line.startswith("| group"))
    assert header.count("MSP") == 3


def test_random_baseline_follows_the_run_seed(stub):
    from experiments.shift import run_shift_experiment

    def flagged_on_clean(seed):
        records = run_shift_experiment("stub", "random_baseline", seed=seed, groups=_stub_groups(0))
        clean = next(r for r in records if r["group"] == "clean")
        return clean["TP"], clean["FP"], clean["threshold"]

    assert flagged_on_clean(0) == flagged_on_clean(0)
    assert flagged_on_clean(0) != flagged_on_clean(1)
