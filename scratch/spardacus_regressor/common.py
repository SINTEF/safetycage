"""Shared utilities for the SpardacusRegressor investigation.

Disposable probe code (see docs/superpowers/plans/spardacus-regresson-plan.md).
Reuses SPARDACUS.fastSPARDA unchanged; nothing here touches package source.
"""
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from scipy.stats import norm, gaussian_kde

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from safetycage.methods.spardacus import SPARDACUS  # noqa: E402


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class MLPRegressor(nn.Module):
    """input -> 64 -> 32 -> 1. Exposes both hidden layers for the layer ablation."""

    def __init__(self, input_dim, h1=64, h2=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, 1)
        self.act = nn.ReLU()

    def forward(self, x):
        h1 = self.act(self.fc1(x))
        h2 = self.act(self.fc2(h1))
        return self.out(h2).squeeze(-1)

    def activations(self, x):
        """Return (layer1_64d, layer2_32d_penultimate) as numpy arrays."""
        with torch.no_grad():
            h1 = self.act(self.fc1(x))
            h2 = self.act(self.fc2(h1))
        return h1.numpy(), h2.numpy()

    def predict(self, x):
        with torch.no_grad():
            return self(x).numpy()


class HeteroscedasticMLP(nn.Module):
    """Same backbone, two-head output (mean, log_var), trained with Gaussian NLL."""

    def __init__(self, input_dim, h1=64, h2=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.mean_head = nn.Linear(h2, 1)
        self.logvar_head = nn.Linear(h2, 1)
        self.act = nn.ReLU()

    def forward(self, x):
        h1 = self.act(self.fc1(x))
        h2 = self.act(self.fc2(h1))
        return self.mean_head(h2).squeeze(-1), self.logvar_head(h2).squeeze(-1)

    def predict_mean_sigma(self, x):
        with torch.no_grad():
            mean, logvar = self(x)
        return mean.numpy(), np.exp(0.5 * logvar.numpy())


def train_mlp(model, x_train, y_train, x_val, y_val, epochs=200, lr=1e-3, patience=20, verbose=False):
    """Plain MSE training with early stopping on val loss. x/y are torch tensors."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        if val_loss < best_val - 1e-6:
            best_val, best_state, bad_epochs = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
        if verbose and epoch % 20 == 0:
            print(f"  epoch {epoch:3d}  val_mse {val_loss:.4f}")

    model.load_state_dict(best_state)
    return model


def train_heteroscedastic_mlp(model, x_train, y_train, x_val, y_val, epochs=300, lr=1e-3, patience=20):
    """Gaussian NLL training: -log N(y; mean(x), exp(logvar(x)))."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def nll(mean, logvar, y):
        return (0.5 * logvar + 0.5 * (y - mean) ** 2 / torch.exp(logvar)).mean()

    best_val, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        mean, logvar = model(x_train)
        loss = nll(mean, logvar, y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            mean_v, logvar_v = model(x_val)
            val_loss = nll(mean_v, logvar_v, y_val).item()
        if val_loss < best_val - 1e-6:
            best_val, best_state, bad_epochs = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------------------
# Stage 1: failure grouping / FailureSpec
# ---------------------------------------------------------------------------
def failure_groups(abs_residuals, low_q=0.5, high_q=0.2):
    """Boolean masks (low_err, high_err) from |r| quantiles on the fit split.

    high_err doubles as the FailureSpec label (worst high_q quantile of |r|),
    per the plan: "This defines the evaluation label and Stage 1's grouping."
    """
    low_cut = np.quantile(abs_residuals, low_q)
    high_cut = np.quantile(abs_residuals, 1 - high_q)
    low_err = abs_residuals <= low_cut
    high_err = abs_residuals >= high_cut
    return low_err, high_err


def failure_label(abs_residuals, fit_abs_residuals, high_q=0.2):
    """FailureSpec applied to new data: fails if |r| exceeds the FIT split's
    high_q cutoff (the cutoff is learned once on the fit split, not re-derived
    per split, so it's a fixed rule applied consistently everywhere)."""
    cutoff = np.quantile(fit_abs_residuals, 1 - high_q)
    return (abs_residuals >= cutoff).astype(int)


# ---------------------------------------------------------------------------
# Stage 2: SPARDA projection (reused unchanged from SPARDACUS)
# ---------------------------------------------------------------------------
def fit_sparda_projection(low_err_activations, high_err_activations):
    """Returns beta_hat (1-D projection vector) -- see notes on dimensionality
    in the design doc: this pairwise low-vs-high formulation always yields a
    single projection direction, not the "1-5 dims" the plan anticipated by
    analogy to the multi-class case.
    """
    beta_hat, wass_dist, cost, best_lambda = SPARDACUS.fastSPARDA(
        np.asarray(low_err_activations, dtype=np.float64),
        np.asarray(high_err_activations, dtype=np.float64),
    )
    return beta_hat, wass_dist


def project(activations, beta_hat):
    return np.asarray(activations, dtype=np.float64) @ beta_hat


# ---------------------------------------------------------------------------
# Stage 3: flexible density (1-D, since beta_hat is a single direction)
# ---------------------------------------------------------------------------
class GaussianDensity1D:
    def fit(self, z):
        self.mean_, self.std_ = np.mean(z), max(np.std(z), 1e-6)
        return self

    def score_samples(self, z):
        return norm.logpdf(z, loc=self.mean_, scale=self.std_)


class KDEDensity1D:
    def fit(self, z):
        self.kde_ = gaussian_kde(z)  # Scott's rule bandwidth
        return self

    def score_samples(self, z):
        return self.kde_.logpdf(z)


class GMMDensity1D:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, z):
        self.gmm_ = GaussianMixture(n_components=self.n_components, random_state=0).fit(z.reshape(-1, 1))
        return self

    def score_samples(self, z):
        return self.gmm_.score_samples(z.reshape(-1, 1))


DENSITY_MODELS = {
    "gaussian": GaussianDensity1D,
    "kde": KDEDensity1D,
    "gmm": GMMDensity1D,
}


# ---------------------------------------------------------------------------
# Stage 4: score (LLR, and single-density typicality ablation)
# ---------------------------------------------------------------------------
def llr_score(z, density_high, density_low):
    """Higher = more high-err-like."""
    return density_high.score_samples(z) - density_low.score_samples(z)


def typicality_score(z, density_all):
    """Ablation: unconditional atypicality, no failure-contrast information."""
    return -density_all.score_samples(z)


# ---------------------------------------------------------------------------
# Stage 5: split conformal p-values
# ---------------------------------------------------------------------------
def conformal_pvalues(calib_scores, test_scores):
    """p(z) = (1 + #{calib >= score(z)}) / (1 + n_calib). Smaller p = more anomalous."""
    calib_scores = np.asarray(calib_scores)
    n = len(calib_scores)
    return np.array([(1 + np.sum(calib_scores >= s)) / (1 + n) for s in test_scores])


# ---------------------------------------------------------------------------
# Stage 6: MCC-threshold decision
# ---------------------------------------------------------------------------
def mcc_from_counts(tp, tn, fp, fn):
    num = tp * tn - fp * fn
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return num / denom if denom > 0 else 0.0


def best_threshold_by_mcc(p_values, y_fail, num_thresholds=200):
    """Flag when p_value <= threshold. Sweeps thresholds, returns the MCC-best one."""
    thresholds = np.linspace(p_values.min(), p_values.max(), num_thresholds)
    best_mcc, best_t = -1.0, thresholds[0]
    for t in thresholds:
        flag = p_values <= t
        tp = np.sum(flag & (y_fail == 1))
        fp = np.sum(flag & (y_fail == 0))
        fn = np.sum((~flag) & (y_fail == 1))
        tn = np.sum((~flag) & (y_fail == 0))
        mcc = mcc_from_counts(tp, tn, fp, fn)
        if mcc > best_mcc:
            best_mcc, best_t = mcc, t
    return best_t, best_mcc


def auroc_safe(scores, y_fail):
    """roc_auc_score, but returns 0.5 if y_fail has only one class (degenerate split)."""
    if len(np.unique(y_fail)) < 2:
        return 0.5
    return roc_auc_score(y_fail, scores)
