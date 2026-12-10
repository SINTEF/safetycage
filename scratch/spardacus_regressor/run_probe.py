"""SpardacusRegressor probe: pipeline vs ablations vs baselines, across seeds.

Disposable investigation script -- see
docs/superpowers/plans/spardacus-regresson-plan.md (the brief) and
docs/design/spardacus-regressor.md (the write-up this feeds).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import fetch_california_housing, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    DENSITY_MODELS, HeteroscedasticMLP, MLPRegressor, auroc_safe,
    best_threshold_by_mcc, conformal_pvalues, failure_groups, failure_label,
    fit_sparda_projection, llr_score, mcc_from_counts, project, train_heteroscedastic_mlp,
    train_mlp, typicality_score,
)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_dataset(name):
    if name == "diabetes":
        d = load_diabetes()
        return d.data, d.target
    if name == "california":
        d = fetch_california_housing()
        return d.data, d.target
    raise ValueError(name)


def to_tensor(x):
    return torch.tensor(x, dtype=torch.float32)


def make_splits(x, y, seed):
    x_model, x_cage, y_model, y_cage = train_test_split(x, y, test_size=0.5, random_state=seed)
    x_mt, x_mv, y_mt, y_mv = train_test_split(x_model, y_model, test_size=0.2, random_state=seed)
    x_cf, x_ctmp, y_cf, y_ctmp = train_test_split(x_cage, y_cage, test_size=0.5, random_state=seed)
    x_cc, x_ct, y_cc, y_ct = train_test_split(x_ctmp, y_ctmp, test_size=0.5, random_state=seed)
    return {
        "model_train": (x_mt, y_mt), "model_val": (x_mv, y_mv),
        "cage_fit": (x_cf, y_cf), "cage_calib": (x_cc, y_cc), "cage_test": (x_ct, y_ct),
    }


def prep_all(splits):
    x_scaler = StandardScaler().fit(splits["model_train"][0])
    y_mean, y_std = splits["model_train"][1].mean(), splits["model_train"][1].std()

    def prep(name):
        xs, ys = splits[name]
        return x_scaler.transform(xs), (ys - y_mean) / y_std

    return {name: prep(name) for name in splits}, y_mean, y_std


def sparda_regressor_probe(model, prepped, layer, low_q, high_q, density_kinds):
    def residuals_and_acts(name):
        xs, ys = prepped[name]
        xt = to_tensor(xs)
        pred = model.predict(xt)
        h1, h2 = model.activations(xt)
        acts = h1 if layer == "layer1" else h2
        return np.abs(pred - ys), acts

    r_fit, acts_fit = residuals_and_acts("cage_fit")
    r_calib, acts_calib = residuals_and_acts("cage_calib")
    r_test, acts_test = residuals_and_acts("cage_test")

    low_err, high_err = failure_groups(r_fit, low_q, high_q)
    if low_err.sum() < 5 or high_err.sum() < 5:
        return {"status": "insufficient_group_size", "n_low_err": int(low_err.sum()), "n_high_err": int(high_err.sum())}

    beta, wass = fit_sparda_projection(acts_fit[low_err], acts_fit[high_err])
    z_fit, z_calib, z_test = project(acts_fit, beta), project(acts_calib, beta), project(acts_test, beta)

    y_fail_calib = failure_label(r_calib, r_fit, high_q)
    y_fail_test = failure_label(r_test, r_fit, high_q)

    out = {
        "status": "ok", "wasserstein": float(wass),
        "n_fit": int(len(r_fit)), "n_calib": int(len(r_calib)), "n_test": int(len(r_test)),
        "n_low_err": int(low_err.sum()), "n_high_err": int(high_err.sum()),
        "test_fail_rate": float(y_fail_test.mean()),
    }

    for kind in density_kinds:
        DensityCls = DENSITY_MODELS[kind]
        try:
            d_low = DensityCls().fit(z_fit[low_err])
            d_high = DensityCls().fit(z_fit[high_err])
            d_all = DensityCls().fit(z_fit)
        except Exception as e:
            out[f"{kind}_error"] = str(e)
            continue

        llr_calib = llr_score(z_calib, d_high, d_low)
        llr_test = llr_score(z_test, d_high, d_low)
        p_calib_self = conformal_pvalues(llr_calib, llr_calib)
        p_test = conformal_pvalues(llr_calib, llr_test)
        thresh, _ = best_threshold_by_mcc(p_calib_self, y_fail_calib)
        flag_test = p_test <= thresh
        tp = int(np.sum(flag_test & (y_fail_test == 1))); fp = int(np.sum(flag_test & (y_fail_test == 0)))
        fn = int(np.sum((~flag_test) & (y_fail_test == 1))); tn = int(np.sum((~flag_test) & (y_fail_test == 0)))

        out[f"{kind}_llr_auroc"] = float(auroc_safe(llr_test, y_fail_test))
        out[f"{kind}_llr_mcc_test"] = float(mcc_from_counts(tp, tn, fp, fn))
        out[f"{kind}_llr_flagged"] = int(flag_test.sum())

        typ_test = typicality_score(z_test, d_all)
        out[f"{kind}_typicality_auroc"] = float(auroc_safe(typ_test, y_fail_test))

    return out


def baseline_ensemble_variance(prepped, input_dim, seed, y_fail_test, n_members=5):
    preds = []
    for m in range(n_members):
        torch.manual_seed(seed * 100 + m)
        model = MLPRegressor(input_dim=input_dim)
        model = train_mlp(
            model, to_tensor(prepped["model_train"][0]), to_tensor(prepped["model_train"][1]),
            to_tensor(prepped["model_val"][0]), to_tensor(prepped["model_val"][1]),
        )
        xt = to_tensor(prepped["cage_test"][0])
        preds.append(model.predict(xt))
    preds = np.stack(preds, axis=0)
    variance_score = preds.var(axis=0)
    return {"ensemble_variance_auroc": float(auroc_safe(variance_score, y_fail_test))}


def baseline_heteroscedastic_sigma(prepped, input_dim, seed, y_fail_test):
    torch.manual_seed(seed)
    model = HeteroscedasticMLP(input_dim=input_dim)
    model = train_heteroscedastic_mlp(
        model, to_tensor(prepped["model_train"][0]), to_tensor(prepped["model_train"][1]),
        to_tensor(prepped["model_val"][0]), to_tensor(prepped["model_val"][1]),
    )
    xt = to_tensor(prepped["cage_test"][0])
    _, sigma_pred = model.predict_mean_sigma(xt)
    return {"heteroscedastic_sigma_auroc": float(auroc_safe(sigma_pred, y_fail_test))}


def baseline_plain_conformal(y_fail_test):
    """Global (non-adaptive) split conformal on |r|: same width for every point,
    so it has no per-sample ranking power by construction. Included to confirm
    that, not to make it competitive."""
    constant_score = np.zeros_like(y_fail_test, dtype=float)  # identical "score" for every point
    return {"plain_conformal_auroc": float(auroc_safe(constant_score, y_fail_test))}


def run_one_seed(dataset_name, seed, density_kinds=("gaussian", "kde", "gmm"), low_q=0.5, high_q=0.2):
    x, y = load_dataset(dataset_name)
    splits = make_splits(x, y, seed)
    prepped, _, _ = prep_all(splits)

    torch.manual_seed(seed)
    model = MLPRegressor(input_dim=x.shape[1])
    model = train_mlp(
        model, to_tensor(prepped["model_train"][0]), to_tensor(prepped["model_train"][1]),
        to_tensor(prepped["model_val"][0]), to_tensor(prepped["model_val"][1]),
    )

    # One shared failure definition (cutoff learned on cage_fit) for every
    # method below, so their AUROCs are comparable -- not each method scoring
    # against its own self-defined notion of "failure".
    r_fit = np.abs(model.predict(to_tensor(prepped["cage_fit"][0])) - prepped["cage_fit"][1])
    r_test = np.abs(model.predict(to_tensor(prepped["cage_test"][0])) - prepped["cage_test"][1])
    y_fail_test = failure_label(r_test, r_fit, high_q)

    result = {"dataset": dataset_name, "seed": seed, "shared_test_fail_rate": float(y_fail_test.mean())}
    result["penultimate"] = sparda_regressor_probe(model, prepped, "penultimate", low_q, high_q, density_kinds)
    result["layer1"] = sparda_regressor_probe(model, prepped, "layer1", low_q, high_q, density_kinds)
    result["baselines"] = {
        **baseline_ensemble_variance(prepped, x.shape[1], seed, y_fail_test),
        **baseline_heteroscedastic_sigma(prepped, x.shape[1], seed, y_fail_test),
        **baseline_plain_conformal(y_fail_test),
    }
    return result


def main():
    datasets = ["diabetes", "california"]
    seeds = [0, 1, 2]
    all_results = []
    for dataset in datasets:
        for seed in seeds:
            print(f"=== {dataset} seed={seed} ===")
            r = run_one_seed(dataset, seed)
            all_results.append(r)
            print(json.dumps(r, indent=2, default=str))

    (RESULTS_DIR / "raw_results.json").write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\nWrote {RESULTS_DIR / 'raw_results.json'}")


if __name__ == "__main__":
    main()
