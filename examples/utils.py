"""Shared helpers for the safetycage examples."""
import sys
from pathlib import Path

__all__ = ["flatten_metrics", "save_result", "fix_pythonpath_if_working_locally"]


def _repo_root() -> Path:
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "src" / "safetycage").is_dir():
            return candidate

    raise FileNotFoundError("Could not locate the repository root from the current directory.")


def flatten_metrics(prefix: str, metrics: dict) -> dict:
    """Flatten a ``{"metric name": value}`` dict into dataframe-friendly columns.

    See ``safetycage.utils.results.flatten_metrics`` for details. Imported
    lazily (like ``save_result`` below) so loading this module never
    requires ``safetycage`` to already be importable -- ``utils.py`` is
    imported first, by ``fix_pythonpath_if_working_locally`` itself, to fix
    that up.
    """
    from safetycage.utils.results import flatten_metrics as _flatten_metrics

    return _flatten_metrics(prefix, metrics)


def save_result(example: str, method: str, **fields) -> Path:
    """Upsert one result record into ``examples/results.json``, keyed by (example, method).

    Every example notebook can call this to contribute a row to a shared
    comparison table across misclassification-detection methods. Re-running
    a notebook replaces its own record rather than duplicating it. Load the
    table later with ``pandas.DataFrame(json.loads(Path("examples/results.json").read_text()))``.
    """
    from safetycage.utils.results import save_result as _save_result

    return _save_result(_repo_root() / "examples" / "results.json", example, method, **fields)


def fix_pythonpath_if_working_locally():
    """Make ``import safetycage`` resolve to this repository's ``src/``.

    ``uv sync`` installs safetycage in editable mode, so this is a no-op for
    anyone following the README. It matters for the reader who opens a
    notebook without syncing while a released safetycage is installed
    elsewhere — without it they would silently exercise the published version
    instead of the working tree.

    Walks up from the current directory rather than checking for a fixed
    directory name, so it works from ``examples/``, ``examples/01-mnist/``, or
    anywhere else inside the clone.

    Returns:
        The path inserted onto ``sys.path``, or None if no checkout was found.
    """
    try:
        root = _repo_root()
    except FileNotFoundError:
        return None

    src = str(root / "src")
    sys.path.insert(0, src)
    return src
