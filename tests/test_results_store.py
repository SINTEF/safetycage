"""Unit tests for safetycage.utils.results (flatten_metrics / save_result).

This is the shared implementation behind examples/utils.py and
experiments/results_store.py, which previously each carried their own copy.
"""
import json

import pytest

from safetycage.utils.results import flatten_metrics, save_result


def test_flatten_metrics_normalizes_keys():
    result = flatten_metrics("no_cage", {"precision (macro)": 0.9})

    assert result == {"no_cage_precision_macro": 0.9}


def test_flatten_metrics_prefixes_every_key():
    result = flatten_metrics("cage_kept", {"accuracy": 0.8, "MCC": 0.5})

    assert result == {"cage_kept_accuracy": 0.8, "cage_kept_MCC": 0.5}


def test_save_result_writes_a_new_record(tmp_path):
    path = tmp_path / "results.json"

    save_result(path, example="mnist", method="MSP", auroc=0.9)

    records = json.loads(path.read_text())
    assert records == [{"example": "mnist", "method": "MSP", "auroc": 0.9}]


def test_save_result_upserts_by_example_and_method(tmp_path):
    path = tmp_path / "results.json"

    save_result(path, example="mnist", method="MSP", auroc=0.9)
    save_result(path, example="mnist", method="MSP", auroc=0.95)

    records = json.loads(path.read_text())
    assert records == [{"example": "mnist", "method": "MSP", "auroc": 0.95}]


def test_save_result_keeps_other_records(tmp_path):
    path = tmp_path / "results.json"

    save_result(path, example="mnist", method="MSP", auroc=0.9)
    save_result(path, example="mnist", method="DOCTOR", auroc=0.8)

    records = json.loads(path.read_text())
    assert len(records) == 2
    assert {r["method"] for r in records} == {"MSP", "DOCTOR"}
