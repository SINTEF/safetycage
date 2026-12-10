"""Shared result-table storage used by SafetyCage.summary() and its callers.

A thin, path-agnostic JSON upsert: examples/utils.py and
experiments/results_store.py each fix their own results.json location and
delegate here, so the upsert-by-(example, method) logic exists in one place.
"""
import json
from pathlib import Path


def _repo_root() -> Path:
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "src" / "safetycage").is_dir():
            return candidate

    raise FileNotFoundError("Could not locate the repository root from the current directory.")


def default_examples_results_path() -> Path:
    """Where ``SafetyCage.summary(save=True)`` writes by default.

    Only resolvable from within this checkout (walks up from the current
    directory looking for ``src/safetycage``) -- pass ``path=`` explicitly
    when calling from outside the repository, e.g. from ``experiments/``.
    """
    return _repo_root() / "examples" / "results.json"


def flatten_metrics(prefix: str, metrics: dict) -> dict:
    """Flatten a ``{"metric name": value}`` dict into dataframe-friendly columns.

    ``{"precision (macro)": 0.9}`` with ``prefix="no_cage"`` becomes
    ``{"no_cage_precision_macro": 0.9}`` -- nested dicts survive a JSON
    round-trip fine, but turn into object columns in a dataframe instead of
    one column per metric.
    """
    return {
        f"{prefix}_{name.replace(' ', '_').replace('(', '').replace(')', '')}": value
        for name, value in metrics.items()
    }


def save_result(path: Path, example: str, method: str, **fields) -> Path:
    """Upsert one result record into the JSON file at ``path``, keyed by (example, method).

    Re-running a combination replaces its own record rather than duplicating
    it. Load the table later with
    ``pandas.DataFrame(json.loads(Path(path).read_text()))``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    results = json.loads(path.read_text()) if path.exists() else []
    results = [r for r in results if not (r["example"] == example and r["method"] == method)]
    results.append({"example": example, "method": method, **fields})

    path.write_text(json.dumps(results, indent=2))
    return path
