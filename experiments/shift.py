"""How safety cages behave when the data shifts.

Each cage is fitted and given its threshold on clean data as usual, then
applied unchanged to damaged CIFAR-10 images and to images from other
datasets (see examples/06-distribution-shift/shift_datasets.py). For every
image the ground truth is "the model's prediction is wrong": damaged images
keep their labels, and images from other datasets have no correct CIFAR-10
class, so every prediction on them counts as wrong.

Each cage's threshold is picked on its pipeline's clean validation split
(maximising MCC, as experiments/run.py does) and then applied unchanged to
every group, since a deployed cage does not know a shift is coming.

Run from the repository root:

    uv run python -m experiments.shift --pipeline cifar10 --safetycage all --seeds 0 1 2
    uv run python -m experiments.shift --pipeline convnext --safetycage msp doctor --device mps

'all' pipelines means cifar10 (MNIST takes no CIFAR-10 images); convnext
needs its weights file and must be named explicitly. Results
are upserted into experiments/shift_results.json and summarised in
experiments/shift_compare.md.
"""
import argparse
import json
import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from safetycage.utils.metrics import MCC, calculate_confusion_rates, precision, recall, specificity

from experiments.registry import PIPELINES, SAFETYCAGES, _cifar10_raw

EXPERIMENTS_DIR = Path(__file__).resolve().parent
SHIFT_EXAMPLE_DIR = EXPERIMENTS_DIR.parent / "examples" / "06-distribution-shift"
sys.path.insert(0, str(SHIFT_EXAMPLE_DIR))
from shift_datasets import DAMAGES, OUTSIDE, damaged_cifar10, outside_datasets  # noqa: E402

RESULTS_PATH = EXPERIMENTS_DIR / "shift_results.json"
COMPARE_PATH = EXPERIMENTS_DIR / "shift_compare.md"
LOGS_DIR = EXPERIMENTS_DIR / "logs"
# Pipelines whose data module takes raw CIFAR-10 images; "all" means these.
SHIFT_PIPELINES = ("cifar10",)
# Cages that draw random numbers through their own random_state; the run seed sets it.
SEEDED_CAGES = ("random_baseline",)
# layers and config are part of the key, so a re-run with another layer choice
# or other --cage-kwargs adds records instead of replacing the earlier ones.
RECORD_KEY = ("pipeline", "method", "layers", "config", "seed", "group")
COMPARE_METRICS = ("recall", "specificity", "MCC", "accuracy")
GROUP_ORDER = ["clean"] + [f"{kind}/{s}" for kind in DAMAGES for s in range(1, 6)] + list(OUTSIDE)


def score_group(incorrect: np.ndarray, flagged: np.ndarray, scores: np.ndarray, cage) -> dict:
    """Confusion-matrix counts and metrics for one group of images.

    Args:
        incorrect: 1 where the model's prediction is wrong, 0 where it is right.
        flagged: True where the cage flagged the sample.
        scores: The cage's statistics, used for AUROC.
        cage: The fitted cage. AUROC comes from its own ``auroc()``, which
            sweeps its ``flag()``, so it is right whichever direction the
            cage flags in (SPARDACUS has no ``leq``).

    Returns:
        dict with ``n``, ``accuracy``, ``flagged_share``, ``TP``, ``FP``,
        ``FN``, ``TN``, ``recall``, ``specificity``, ``precision``, ``MCC``,
        ``AUROC``. A metric that needs both right and wrong predictions is
        None when the group has only one kind (e.g. images from other
        datasets, which are all wrong).
    """
    incorrect = np.asarray(incorrect).astype(int)
    flagged = np.asarray(flagged).astype(int)
    scores = np.asarray(scores, dtype=float)
    counts = calculate_confusion_rates(incorrect, flagged)
    TP, TN, FP, FN = (int(counts[k]) for k in ("TP", "TN", "FP", "FN"))
    has_wrong, has_right = TP + FN > 0, TN + FP > 0
    both = has_wrong and has_right

    def metric(fn, defined):
        return float(fn(TP, TN, FP, FN)) if defined else None

    return {
        "n": int(len(incorrect)),
        "accuracy": float(1 - incorrect.mean()),
        "flagged_share": float(flagged.mean()),
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "recall": metric(recall, has_wrong),
        "specificity": metric(specificity, has_right),
        "precision": metric(precision, both),
        "MCC": metric(MCC, both),
        "AUROC": float(cage.auroc(y_true=incorrect, y_pred=scores)) if both else None,
    }


def _key(row: dict) -> tuple:
    # Records written before "config" existed count as the default config "".
    return tuple(json.dumps(row.get(k, "" if k == "config" else None)) for k in RECORD_KEY)


def upsert_records(path: Path, records: list[dict]) -> None:
    """Add records to a JSON list file, replacing any with the same ``RECORD_KEY``."""
    path = Path(path)
    rows = json.loads(path.read_text()) if path.exists() else []
    position = {_key(row): i for i, row in enumerate(rows)}
    for record in records:
        key = _key(record)
        if key in position:
            rows[position[key]] = record
        else:
            position[key] = len(rows)
            rows.append(record)
    path.write_text(json.dumps(rows, indent=2) + "\n")


def _mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return f"{np.mean(values):.3f} ± {std:.3f}"


def write_compare(records: list[dict], path: Path) -> None:
    """Write a markdown summary: per pipeline and metric, groups x methods, mean ± std over seeds."""
    lines = [
        "# Distribution-shift comparison",
        "",
        "Generated by `python -m experiments.shift` from `shift_results.json`.",
        "Cells are mean ± standard deviation over seeds; n/a where the metric is",
        "undefined (e.g. specificity on images from other datasets, which the",
        "model always gets wrong).",
    ]
    for pipeline in dict.fromkeys(r["pipeline"] for r in records):
        rows = [r for r in records if r["pipeline"] == pipeline]
        # One column per method, split further by layers and config when they vary.
        show_layers = len({json.dumps(r.get("layers")) for r in rows}) > 1
        def column(r):
            label = r["method"]
            if show_layers and r.get("layers"):
                label += f" ({', '.join(r['layers'])})"
            if r.get("config"):
                label += f" {r['config']}"
            return label
        methods = list(dict.fromkeys(column(r) for r in rows))
        present = set(r["group"] for r in rows)
        groups = [g for g in GROUP_ORDER if g in present] + sorted(present - set(GROUP_ORDER))
        lines += ["", f"## {pipeline}"]
        for metric in COMPARE_METRICS:
            lines += ["", f"### {metric}", "", "| group | " + " | ".join(methods) + " |",
                      "| --- | " + " | ".join("---" for _ in methods) + " |"]
            for group in groups:
                cells = [
                    _mean_std([r.get(metric) for r in rows if r["group"] == group and column(r) == method])
                    for method in methods
                ]
                lines.append(f"| {group} | " + " | ".join(cells) + " |")
    Path(path).write_text("\n".join(lines) + "\n")


def shift_groups(seed: int) -> dict:
    """Every group of raw CIFAR-10-format images: ``{name: (images, labels or None)}``.

    ``clean`` is CIFAR-10's own test split, which no model or cage is fitted
    on; then the 30 damaged sets (``"<damage>/<strength>"``) and the four
    sets from other datasets, whose labels are None.
    """
    x_test, y_test = _cifar10_raw(train=False)
    groups = {"clean": (x_test, y_test)}
    groups.update(damaged_cifar10(x_test, y_test, seed=seed))
    groups.update({name: (images, None) for name, images in outside_datasets(SHIFT_EXAMPLE_DIR / "data", seed=seed).items()})
    return groups


def run_shift_experiment(pipeline, safetycage, seed, device="cpu", cage_kwargs=None, pipeline_kwargs=None, groups=None):
    """Fit one cage on one pipeline, then score it on every shift group.

    Args:
        pipeline (str): Key into ``experiments.registry.PIPELINES``.
        safetycage (str): Key into ``experiments.registry.SAFETYCAGES``.
        seed (int): Seeds numpy's and torch's global generators before fitting,
            and the random parts of the shifted images.
        device (str): Torch device for the pipeline's model.
        cage_kwargs (dict, optional): Overrides for the cage's default constructor kwargs.
        pipeline_kwargs (dict, optional): Extra kwargs for the pipeline factory.
        groups (dict, optional): Output of ``shift_groups``; built here if None.

    Returns:
        list[dict]: One record per group.
    """
    import torch

    if groups is None:
        groups = shift_groups(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_module, data_module = PIPELINES[pipeline](device=device, **(pipeline_kwargs or {}))
    cage_cls, default_kwargs = SAFETYCAGES[safetycage]
    kwargs = {**default_kwargs, **(cage_kwargs or {})}
    if safetycage in SEEDED_CAGES:
        # random by design: its own random_state would otherwise stay fixed across seeds
        kwargs.setdefault("random_state", seed)
    cage = cage_cls(model_module=model_module, data_module=data_module, **kwargs)
    cage.fit(find_threshold=True, metric_fn=MCC)

    records = []
    for group, (images, labels) in groups.items():
        x, y = data_module._transform(images, np.zeros(len(images), dtype=np.int64) if labels is None else labels)
        y_pred = np.asarray(model_module._get_predictions(x))
        scores = np.asarray(cage.predict(x, y_pred), dtype=float).reshape(-1)
        incorrect = np.ones(len(y_pred), dtype=int) if labels is None else (y_pred != y).astype(int)
        flagged = np.asarray(cage.flag(scores), dtype=bool)
        records.append({
            "pipeline": pipeline,
            "method": type(cage).__name__,
            "layers": list(getattr(model_module, "selected_layers", []) or []),
            "config": json.dumps(cage_kwargs, sort_keys=True) if cage_kwargs else "",
            "seed": int(seed),
            "group": group,
            "threshold": float(cage.threshold),
            **score_group(incorrect, flagged, scores, cage),
        })
    return records


def _logger():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = LOGS_DIR / f"shift_{datetime.now():%Y%m%d_%H%M%S}.log"
    logger = logging.getLogger(f"experiments.shift.{path.stem}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger, path


def _json_arg(parser, text, flag):
    if text is None:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        parser.error(f"{flag} is not valid JSON: {e}")
    if not isinstance(value, dict):
        parser.error(f"{flag} must be a JSON object")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", nargs="+", required=True,
                        help=f"Pipeline name(s), or 'all' ({', '.join(SHIFT_PIPELINES)}). Registered: {sorted(PIPELINES)}")
    parser.add_argument("--safetycage", nargs="+", required=True,
                        help=f"Safety cage name(s), or 'all'. Registered: {sorted(SAFETYCAGES)}")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cage-kwargs", default=None, help="JSON dict of constructor overrides for every cage.")
    parser.add_argument("--pipeline-kwargs", default=None,
                        help='JSON dict for the pipeline factory, e.g. \'{"layers": ["features"]}\' for convnext.')
    args = parser.parse_args(argv)

    pipelines = list(SHIFT_PIPELINES) if args.pipeline == ["all"] else args.pipeline
    safetycages = sorted(SAFETYCAGES) if args.safetycage == ["all"] else args.safetycage
    for flag, names, registry in (("--pipeline", pipelines, PIPELINES), ("--safetycage", safetycages, SAFETYCAGES)):
        unknown = [n for n in names if n not in registry]
        if unknown:
            parser.error(f"unknown {flag} value(s) {unknown}; registered: {sorted(registry)}")
    cage_kwargs = _json_arg(parser, args.cage_kwargs, "--cage-kwargs")
    pipeline_kwargs = _json_arg(parser, args.pipeline_kwargs, "--pipeline-kwargs")

    logger, log_path = _logger()
    logger.info(f"Logging to {log_path}")
    total, succeeded = 0, 0
    for seed in args.seeds:
        groups = shift_groups(seed)
        for pipeline in pipelines:
            for safetycage in safetycages:
                total += 1
                logger.info(f"=== {pipeline} / {safetycage} / seed {seed} ===")
                try:
                    records = run_shift_experiment(
                        pipeline, safetycage, seed, device=args.device, cage_kwargs=cage_kwargs,
                        pipeline_kwargs=pipeline_kwargs, groups=groups,
                    )
                except Exception:
                    logger.info("  FAILED:\n" + traceback.format_exc())
                    continue
                upsert_records(RESULTS_PATH, records)
                clean = next((r for r in records if r["group"] == "clean"), records[0])
                logger.info(f"  clean: recall={clean['recall']} specificity={clean['specificity']} AUROC={clean['AUROC']}")
                succeeded += 1

    if RESULTS_PATH.exists():
        write_compare(json.loads(RESULTS_PATH.read_text()), COMPARE_PATH)
    logger.info(f"\n{succeeded} of {total} combinations succeeded.")
    logger.info(f"Results: {RESULTS_PATH}\nSummary: {COMPARE_PATH}\nLog: {log_path}")


if __name__ == "__main__":
    main()
