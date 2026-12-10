"""Local result storage for experiments/, decoupled from examples/results.json.

Same upsert-by-(example, method) shape as examples/utils.py's save_result,
kept as a separate small file so experiments/ doesn't need to reach into
examples/ just to record its own results.
"""
from pathlib import Path

from safetycage.utils.results import flatten_metrics, save_result as _save_result

__all__ = ["flatten_metrics", "save_result", "RESULTS_PATH"]

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def save_result(example: str, method: str, **fields) -> Path:
    """Upsert one result record into ``experiments/results.json``, keyed by (example, method).

    Re-running a combination replaces its own record rather than duplicating
    it. Load the table later with
    ``pandas.DataFrame(json.loads(Path("experiments/results.json").read_text()))``.
    """
    return _save_result(RESULTS_PATH, example, method, **fields)
