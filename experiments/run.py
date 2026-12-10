"""Run misclassification-detection experiments across pipelines and safety cage methods.

Fits every (pipeline, safety cage) combination requested with
``fit(find_threshold=True)`` -- training on the pipeline's cage-train split
and picking a threshold on its cage-val split in one call -- then evaluates
once on the held-out cage-test split. Each combination appends a row to
``experiments/results.json`` (upserted by (pipeline, method), so re-running
a combination replaces its own row). Every run's console output is also
written to a timestamped file under ``experiments/logs/``.

Usage:
    python -m experiments.run --pipeline mnist --safetycage msp doctor red spardacus mahalanobis random_baseline
    python -m experiments.run --pipeline mnist cifar10 --safetycage msp random_baseline

A failed combination (e.g. a missing checkpoint) is reported and skipped
rather than aborting the whole sweep.
"""
import argparse
import contextlib
import io
import json
import logging
import traceback
from datetime import datetime
from pathlib import Path

from experiments.registry import DEFAULT_PIPELINES, PIPELINES, SAFETYCAGES
from experiments.results_store import RESULTS_PATH
from safetycage.utils.metrics import MCC

LOGS_DIR = Path(__file__).resolve().parent / "logs"
METRIC_FUNCTIONS = {"MCC": MCC}

logger = logging.getLogger("experiments")


def _setup_logging():
    """Log to the console and to a fresh timestamped file under experiments/logs/."""
    LOGS_DIR.mkdir(exist_ok=True)
    log_path = LOGS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}.log"

    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(message)s")
    for handler in (logging.FileHandler(log_path), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return log_path


def run_experiment(pipeline, safetycage, device="cpu", metric_fn=MCC, cage_kwargs=None, pipeline_kwargs=None):
    """Fit one safety cage on one pipeline and evaluate it on the held-out test split.

    Args:
        pipeline (str): Key into ``experiments.registry.PIPELINES``.
        safetycage (str): Key into ``experiments.registry.SAFETYCAGES``.
        device (str): Torch device to load the pipeline's model onto.
        metric_fn (callable): Metric maximized when picking the threshold.
        cage_kwargs (dict, optional): Overrides for the cage's default constructor kwargs.
        pipeline_kwargs (dict, optional): Extra kwargs for the pipeline factory,
            e.g. ``{"retrain": True}`` for ``mnist`` to train a fresh model
            instead of loading its checkpoint.

    Returns:
        dict: The record appended to ``experiments/results.json``.
    """
    model_module, data_module = PIPELINES[pipeline](device=device, **(pipeline_kwargs or {}))

    cage_cls, default_kwargs = SAFETYCAGES[safetycage]
    kwargs = {**default_kwargs, **(cage_kwargs or {})}
    cage = cage_cls(model_module=model_module, data_module=data_module, **kwargs)

    cage.fit(find_threshold=True, metric_fn=metric_fn)

    # eval()'s own metric_fn defaults to classifier_metrics -- unrelated to
    # the metric_fn above, which only picks the threshold.
    record = cage.eval()
    # summary() always prints -- capture that instead of letting it bypass
    # this module's own console+file logging, then log the captured text so
    # both handlers still see it.
    with contextlib.redirect_stdout(io.StringIO()) as captured:
        cage.summary(record, save=True, example=pipeline, path=RESULTS_PATH)
    logger.info(captured.getvalue().rstrip("\n"))

    return record


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--pipeline", nargs="+", required=True,
        help=f"Pipeline name(s), or 'all' ({', '.join(DEFAULT_PIPELINES)}). Registered: {sorted(PIPELINES)}",
    )
    parser.add_argument(
        "--safetycage", nargs="+", required=True,
        help=f"Safety cage name(s), or 'all'. Registered: {sorted(SAFETYCAGES)}",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--metric", default="MCC", choices=sorted(METRIC_FUNCTIONS))
    parser.add_argument(
        "--retrain", action="store_true",
        help="Train a fresh model from scratch instead of loading its checkpoint.",
    )
    parser.add_argument(
        "--cage-kwargs", default=None,
        help="JSON dict of constructor kwarg overrides applied to every requested "
        "safety cage, e.g. red's epoch count: "
        "'{\"training_iterations\": 20, \"num_inducing_points\": 100}'. "
        "Only override kwargs the requested method(s) actually accept -- mixing "
        "--safetycage red msp with red-only kwargs will fail msp's constructor.",
    )
    args = parser.parse_args()

    pipelines = list(DEFAULT_PIPELINES) if args.pipeline == ["all"] else args.pipeline
    safetycages = sorted(SAFETYCAGES) if args.safetycage == ["all"] else args.safetycage

    for flag, names, registry in (("--pipeline", pipelines, PIPELINES), ("--safetycage", safetycages, SAFETYCAGES)):
        unknown = [n for n in names if n not in registry]
        if unknown:
            parser.error(f"unknown {flag} value(s) {unknown}; registered: {sorted(registry)}")

    if args.cage_kwargs is not None:
        try:
            cage_kwargs = json.loads(args.cage_kwargs)
        except json.JSONDecodeError as e:
            parser.error(f"--cage-kwargs is not valid JSON: {e}")
        if not isinstance(cage_kwargs, dict):
            parser.error("--cage-kwargs must be a JSON object, e.g. '{\"training_iterations\": 20}'")
    else:
        cage_kwargs = None

    args.pipeline, args.safetycage = pipelines, safetycages
    metric_fn = METRIC_FUNCTIONS[args.metric]
    pipeline_kwargs = {"retrain": True} if args.retrain else None
    combinations = [(p, s) for p in args.pipeline for s in args.safetycage]
    succeeded = 0

    log_path = _setup_logging()
    logger.info(f"Logging to {log_path}")

    for pipeline, safetycage in combinations:
        logger.info(f"=== {pipeline} / {safetycage} ===")
        try:
            run_experiment(
                pipeline, safetycage, device=args.device, metric_fn=metric_fn,
                cage_kwargs=cage_kwargs, pipeline_kwargs=pipeline_kwargs,
            )
            succeeded += 1
        except Exception:
            logger.info("  FAILED:")
            logger.info(traceback.format_exc())

    logger.info(f"\n{succeeded} of {len(combinations)} combinations succeeded.")
    logger.info(f"Results: {Path(__file__).resolve().parent / 'results.json'}")
    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
