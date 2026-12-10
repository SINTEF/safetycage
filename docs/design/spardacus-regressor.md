# `SpardacusRegressor` — investigation and design

**Status:** investigation complete for the regressor case (this doc); the forecaster
case (`SpardacusForecaster`, brief §5) was explicitly deferred — see
[Scope actually covered](#scope-actually-covered).
**Brief:** `docs/superpowers/plans/spardacus-regresson-plan.md`.
**Probes:** `scratch/spardacus_regressor/` (`common.py`, `run_probe.py`,
`results/raw_results.json`). Disposable; nothing in `src/` changed.

---

## Scope actually covered

The brief covers both a regressor (§4) and a forecaster (§5, RNN-specific:
exposure bias, exchangeability-broken conformal, drift-detection martingales).
On the user's explicit instruction, this pass covers **§1–4 and §6 as applied
to the regressor only**. §5 (forecasting) is untouched — none of its claims
below should be read as covering it. That's a substantial remaining brief on
its own (three literature-positioning tasks against specific cited papers,
sequential calibration, a drift martingale), not a small addition to this one.

Within the regressor scope, also not done, for time:
- A third probe dataset (brief asks for 2–3; this used 2 — `diabetes`,
  n=442, and `california`, n=20640, both from `sklearn.datasets`).
- The normalizing-flow density comparison (brief §3 Stage 3). Reasoned about
  in [§3](#stage-3-density-gaussian-vs-kde-vs-gmm-flow-not-run), not run.
- The distance-correlation-maximizing alternative to quantile-threshold
  grouping (brief §3 Stage 1, "unthresholded variant").
- Multiple architectures / hidden-layer widths for the layer ablation (one
  fixed 2-hidden-layer MLP was used throughout).

---

## 1. The dimensionality correction (read this first — it changes Stage 3)

The brief's Stage 3 (§3) frames the projected space as "1–5 dims", by analogy
to the per-class projections in classification `SPARDACUS`. That analogy
doesn't transfer. Reading `SPARDACUS.fastSPARDA`
(`src/safetycage/methods/spardacus.py:638`) directly: it takes two sample
sets and returns **one** projection vector `beta_hat` (`spardacus.py:739`,
`beta_hat = beta_hat/np.linalg.norm(beta_hat)`, a 1-D array over the
activation's feature dimension, not a matrix). In classification, "1–5 dims"
comes from having one such vector *per class* and stacking them; with
conditioning removed there is exactly one contrast (low-err vs. high-err), so
exactly one projection vector, so **the projected space is always
1-dimensional** for this pairwise formulation.

**Consequence for Stage 3:** density estimation here is always over a scalar,
not a handful of dimensions. That's easier than the brief anticipated, and it
changes the calculus on flexible density — see [§3](#stage-3-density-gaussian-vs-kde-vs-gmm-flow-not-run).

*(Marked as fact, not hypothesis: this follows from reading the code, not from a probe.)*

---

## 2. Method sketch actually implemented

```
h_penultimate  →  SPARDA projection (fastSPARDA, reused as-is)  →  z (scalar)
              (fit on bottom-50%/top-20% |r| groups on cage_fit)
                     ↓
        density_low.fit(z | low-err) , density_high.fit(z | high-err)
                     ↓
        score(z) = log density_high(z) − log density_low(z)     [LLR]
                     ↓
        split-conformal p-value against cage_calib LLR scores
                     ↓
        MCC-threshold on p-value vs. FailureSpec label
```

`FailureSpec` here is exactly the brief's default: worst-quantile-of-|r|,
same cutoff (learned once on `cage_fit`) used both to build the high-err
group (Stage 1) and to label failures for evaluation (§3 "Failure
definition") — confirmed to be the same quantity by design, not by accident:
`scratch/spardacus_regressor/common.py`'s `failure_groups` and
`failure_label` both key off the same `high_q` cutoff.

Splits used per probe run (`run_probe.py:make_splits`): dataset → 50/50
model-half / cage-half (mirroring the existing classification examples,
e.g. `examples/01-mnist/tutorial.ipynb`'s model/cage split) → cage-half into
`cage_fit` (Stage 1+2+3) / `cage_calib` (Stage 5 conformal + Stage 6
threshold) / `cage_test` (evaluation), each 50/50/... i.e. 25%/25% of the
cage half. One simplification from the brief: `cage_calib` is reused for
*both* conformal calibration and MCC-threshold selection rather than a fifth
split — conformal validity only requires the calibration set be disjoint
from what fit the density, not that it be used for nothing else, so this is
safe, just not maximally separated.

---

## 3. Empirical findings

All numbers: mean ± std over 3 seeds (`seeds=[0,1,2]` in `run_probe.py`),
each seed re-drawing the model/cage split, retraining the regressor from
scratch, and refitting SPARDA. Full per-seed data in
`scratch/spardacus_regressor/results/raw_results.json`.

### LLR beats single-density typicality (confirms the brief's §2 reasoning)

The brief's central claim in dropping conditioning (§2) is that a pure
typicality score is insufficient and the likelihood-ratio fixes it. That's
the one part of the design most strongly confirmed:

| dataset | layer | LLR AUROC | typicality-only AUROC (ablation) |
| --- | --- | --- | --- |
| california | penultimate | 0.629 ± 0.106 (gaussian) | 0.479 ± 0.033 |
| california | penultimate | 0.664 ± 0.096 (kde) | 0.595 ± 0.071 |
| diabetes | penultimate | 0.580 ± 0.071 (gaussian) | 0.476 ± 0.023 |

Typicality-only sits at or below chance (0.5) in most configurations — a
purely unconditional density genuinely carries close to no signal about
*failure*, exactly as §2 predicted. LLR recovers real, if moderate,
discriminative power. **Confirmed by experiment.**

### Layer ablation: does not invert (penultimate still wins)

The brief's open scientific question (§4): does the layer-importance profile
invert for regression, since a scalar output carries no self-referential
confidence? On this architecture (`MLPRegressor`: input → 64 → 32 → 1,
`scratch/spardacus_regressor/common.py`), penultimate (32-dim, pre-output)
beats the earlier 64-dim layer on both datasets and all three density
choices:

| dataset | penultimate (gaussian LLR) | layer1 (gaussian LLR) |
| --- | --- | --- |
| california | 0.629 ± 0.106 | 0.533 ± 0.037 |
| diabetes | 0.580 ± 0.071 | 0.564 ± 0.066 |

**Answer: no inversion observed.** The deepest hidden layer remains the most
informative one, same qualitative result as classification `SPARDACUS`. This
is a genuine, if modest, empirical answer to the brief's headline question —
not the "publishable inversion" the brief flagged as the exciting outcome,
but a real result rather than an untested guess. Caveat: only one 2-hidden-layer
architecture was tested; a deeper network is the natural next probe (see
[Roadmap](#5-prioritized-roadmap)).

### Stage 3 density: Gaussian vs. KDE vs. GMM — flow not run

Given [§1](#1-the-dimensionality-correction-read-this-first--it-changes-stage-3),
this comparison is over a scalar, not several dimensions. KDE has a small,
consistent edge; GMM is roughly tied with Gaussian; none of the differences
clearly exceed the seed-to-seed noise:

| dataset | gaussian | kde | gmm |
| --- | --- | --- | --- |
| california (penultimate) | 0.629 ± 0.106 | 0.664 ± 0.096 | 0.643 ± 0.104 |
| diabetes (penultimate) | 0.580 ± 0.071 | 0.543 ± 0.045 | 0.544 ± 0.020 |

The brief predicted "KDE or a small GMM to win... flows are likely
over-engineered here, and that is a fine result to report." The
KDE-slightly-ahead pattern is consistent with that, but the margin is small
enough (and the std large enough, especially on `california`) that calling
it a real win over Gaussian would overstate this evidence. **Hypothesis,
weakly supported:** at 1-D, the Gaussian ablation is already a reasonably
competitive baseline; flexible density buys a small, not dramatic,
improvement. The normalizing-flow arm was not run — implementing and tuning
a MAF/RealNVP is real effort for a dimensionality where the brief itself
predicted it wouldn't be needed, and the KDE/GMM results give no signal that
would change that prediction. If this is wrong, the ablation results above
would be the place a flow-vs-KDE probe should start.

### Stability under resampling — the risk the brief called out, materialized

The brief (§2) named this as the first-order concern of dropping
conditioning. It's real, and severe:

| dataset | seed | penultimate gaussian LLR AUROC |
| --- | --- | --- |
| california | 0 | 0.671 |
| california | 1 | 0.734 |
| california | 2 | **0.483** (chance) |
| diabetes | 0 | 0.653 |
| diabetes | 1 | 0.603 |
| diabetes | 2 | 0.484 (chance) |

Same dataset, same architecture, same fitting procedure — a >0.25 AUROC swing
from reshuffling the split. **Confirmed by experiment**, and worse than a
first read of the brief suggests: this isn't "the method is somewhat
sensitive," it's "on roughly one seed in three, the fitted projection carries
no usable signal."

**Follow-up experiment run to isolate the cause:** re-fit `fastSPARDA` five
times on the *identical* `california` seed=2 fit-split (zero resampling,
only `fastSPARDA`'s own internal randomness varying — it calls
`SPARDACUS.randomProjectionSearch` (`spardacus.py:862`), which draws from
`scipy.stats.multivariate_normal.rvs` on the global, unseeded random state,
with no `random_state` parameter exposed anywhere in the `fastSPARDA` call
chain). Result: **identical** `wasserstein` (2.4042) and AUROC (0.4834) all
five times. **This rules out optimizer noise as the cause of that particular
bad fit** — `l1SPARDA`'s hill-climbing converges to the same optimum
regardless of the random restart draws, at least here. The instability is
real resampling sensitivity of what the projection finds, not noise in how
it's found. That's a more specific, more actionable finding than "the method
is unstable": it says the failure mode is about *which fit-split you happen
to draw*, not about *re-running the same fit twice*, so mitigations should
target the former (e.g. bagging over resamples, sanity-checking the fitted
Wasserstein distance itself as a confidence signal before trusting the
projection) rather than the latter (e.g. seeding, multiple restarts of the
same fit — those wouldn't have helped this case).

**Open question, not settled here:** *why* does the projection fail on some
fit-splits? Candidates not yet tested: fit-split size (this used ~25% of the
cage half, i.e. `n_fit=5160` for `california`, `n_fit=110` for `diabetes` —
plausibly too small especially for `diabetes`), an unlucky high-err group
that happens to be uninformative for this particular resample, or a genuine
multi-modality in the failure-relevant direction that a single linear
projection can't capture in some resamples but can in others.

### Baselines: mixed, and one baseline this does not clearly beat

The brief (§4) requires reporting plainly if the method loses to standard
baselines. It does, on the stronger of the two:

| dataset | SpardacusRegressor (best config, mean) | ensemble variance | heteroscedastic σ | plain conformal |
| --- | --- | --- | --- | --- |
| california | 0.664 ± 0.096 (kde, penultimate) | 0.583 ± 0.011 | **0.759 ± 0.007** | 0.500 ± 0.000 |
| diabetes | 0.580 ± 0.071 (gaussian, penultimate) | 0.630 ± 0.017 | 0.578 ± 0.050 | 0.500 ± 0.000 |

- **vs. deep-ensemble variance** (5-member `MLPRegressor` ensemble,
  predictive variance as score): roughly comparable mean AUROC on both
  datasets, but ensemble variance is dramatically more *stable*
  (std 0.011–0.017 vs. SpardacusRegressor's 0.02–0.11) — on
  `california` specifically, ensemble variance never gets close to
  SpardacusRegressor's best seeds, but it also never craters like
  SpardacusRegressor's seed 2 did. Neither method "wins" outright; ensemble
  variance is the safer default today given the stability finding above.
- **vs. heteroscedastic predictive σ** (two-head MLP, mean + log-variance,
  Gaussian NLL training): clearly and consistently ahead of
  SpardacusRegressor on `california` (0.759 vs. 0.664 best-config mean, and
  the gap holds against *every* SpardacusRegressor seed, including its best
  one at 0.734). On `diabetes` the two are statistically indistinguishable
  (0.578 vs. 0.580, both within a std of each other). **This is the
  "cannot beat ensemble variance" instruction generalized to a stronger
  baseline, and the honest answer on the larger, more reliable dataset is
  that SpardacusRegressor currently does not beat it.**
- **vs. plain (non-adaptive) split conformal on `|r|`**: exactly 0.500 ±
  0.000 everywhere, as designed — a single global interval width carries no
  per-sample ranking information by construction. This is a correctness
  check on the probe, not a finding about the method.

### Sample size

`diabetes` (n=442, `n_fit=110`) is uniformly noisier and weaker than
`california` (n=20640, `n_fit=5160`) across every configuration above. Not
surprising, but worth stating as an explicit deployment constraint: this
method, as implemented, needs meaningfully more calibration data than a
tabular dataset of MNIST-tutorial scale would supply.

---

## 4. Class/protocol sketch

Per brief §1.1 ("duplicate when in doubt") and the open naming question
(§1, left for Joel): the sketch below assumes **`SpardacusRegressor`** now,
with `SpardacusForecaster` as a distinct sibling class later (not designed
here — deferred, see [Scope](#scope-actually-covered)). The cost if a shared
base turns out to be right instead: some duplicated `fit()`/`predict()`
control flow between the two classes, which is cheap to notice and merge
later; the reverse mistake (building a shared base that turns out wrong for
`SpardacusForecaster`'s temporal-split/conformal-calibrator requirements from
brief §5) is more expensive to unwind, so start separate.

```python
class SpardacusRegressor(SafetyCage):
    """Likelihood-ratio failure detector for regression, in a SPARDA-projected
    scalar subspace. See docs/design/spardacus-regressor.md.

    Unlike SPARDACUS, there is no per-class conditioning: one global
    low-err/high-err contrast, one projection, one pair of densities.
    """

    def __init__(self, model_module, data_module, **kwargs):
        # low_q, high_q: Stage-1 quantile cutoffs (defaults 0.5 / 0.2, "tune it" per brief).
        # density: "gaussian" | "kde" | "gmm" (Stage 3 choice; see §3 above --
        #   no default recommended yet, pending the flow comparison and a
        #   probe on why kde's edge is inconsistent across datasets).
        # failure_tolerance: FailureSpec -- (tau,) symmetric, (tau_lo, tau_hi)
        #   asymmetric, or None for the self-calibrating worst-high_q-quantile
        #   default (brief §3 "Failure definition").
        ...

    def fit(self, x=None, y=None, y_pred=None,
            find_threshold=False, metric_fn=None, x_val=None, y_val=None,
            search="uniform", num_thresholds=1000, greater_is_better=True) -> None:
        # 1. Residuals on the fit split -> FailureSpec -> low_err/high_err masks.
        # 2. SPARDACUS.fastSPARDA(activations[low_err], activations[high_err]) -- reused unchanged.
        # 3. Fit density_low, density_high on the projected scalar per group.
        # 4. Fit density_all too, only if an ablation/typicality mode is exposed.
        # Same find_threshold=True opt-in as every other method
        # (SafetyCage.fit_threshold(), safetycage.py:198) -- no new API shape needed here.
        ...

    def predict(self, x, y_pred) -> np.ndarray:
        # activations -> project -> LLR against density_low/density_high.
        # Returns the LLR, not yet a p-value -- matches predict()'s existing
        # contract across every other method (a per-sample statistic).
        ...

    # flag()/find_best_threshold() inherited from SafetyCage unchanged --
    # nothing here needs SPARDACUS's own overrides (which exist only for its
    # per-class NaN/unreliable-class bookkeeping; this method has no classes).
```

**What's shared with classification `SPARDACUS`, and why it's safe:**

- `SPARDACUS.fastSPARDA` / `l1SPARDA` / `randomProjectionSearch` /
  `projectedWasserstein` (`spardacus.py:638,745,862,918`) — all four are
  already `@staticmethod`s taking plain arrays, no `self` state. Calling
  `SPARDACUS.fastSPARDA(...)` directly from `SpardacusRegressor` (as the
  probes do) reuses them with zero risk to classification behavior, since
  nothing about them changes. This is the one piece of literal code reuse
  the brief anticipated (§1.1, §3 Stage 2) and it holds up.
- Everything else — `fit()`/`predict()` control flow, the LLR scoring,
  conformal calibration — is new and regression-specific, per the brief's
  instruction to duplicate rather than generalize. No shared base class
  needed for that part; `SafetyCage` is already the shared base and is
  sufficient.

---

## 5. Prioritized roadmap

Each item independently shippable; ordered so each one can invalidate or
inform the next rather than assuming the full pipeline works before
checking any of it.

1. **(smallest first increment)** Ship `SpardacusRegressor` with the
   Gaussian density only, LLR scoring, split conformal, on one dataset in an
   example notebook — deliberately *not* KDE/GMM yet. This is the minimum
   slice that tests the part of the design most strongly confirmed here (LLR
   over typicality) without committing to the density-choice question this
   investigation left open.
2. Add the KDE/GMM options behind the same interface once (1) is stable, with
   the density comparison surfaced to the user rather than hidden — the
   findings above don't support silently picking one.
3. Investigate the resampling-instability failure mode directly (why some
   fit-splits produce an uninformative projection) before recommending this
   method for any real deployment decision. This is now the top blocking
   risk, not a nice-to-have — see [Risk register](#6-risk-register).
4. Re-run the layer ablation on a deeper architecture (3+ hidden layers) to
   check whether the "no inversion" finding is an artifact of only having
   two layers to compare.
5. Run the normalizing-flow arm of Stage 3, now that Gaussian/KDE/GMM give a
   concrete baseline to beat — if it doesn't clearly beat KDE, that's the
   brief's own predicted (and now doubly-supported) result and flows can be
   dropped from consideration with evidence instead of prediction.
6. Only after 3–5: revisit the heteroscedastic-σ baseline comparison. If the
   instability fix in (3) doesn't close the gap on `california`, that's a
   real finding about this method's ceiling relative to a much simpler
   baseline, and worth surfacing to Joel as a go/no-go question before
   further investment.
7. `SpardacusForecaster` (brief §5) — entirely separate, larger effort;
   start from Vovk's conformal test martingales paper as instructed, not
   from this regressor's code.

---

## 6. Risk register

| Risk | Could sink | Cheapest early experiment |
| --- | --- | --- |
| Resampling instability (confirmed, §3) | The whole method's reliability | Run the fit-split-only ablation across more seeds/dataset sizes to find what predicts a bad fit (small `n_fit`? a specific high-err group composition?) before building anything on top |
| Doesn't beat heteroscedastic σ on larger data (confirmed, §3) | The case for shipping this over a much simpler baseline | Same as roadmap item 6 — revisit only after the instability fix, since today's comparison may be measuring the instability, not the method's ceiling |
| `fastSPARDA`'s optimizer has no `random_state` (confirmed, §3) | Reproducibility of any reported result, and of item 3 above's investigation itself | Small, contained change: thread a `random_state` through `fastSPARDA` → `randomProjectionSearch`'s `multivariate_normal.rvs` call (`spardacus.py:891`) — this is the one place this investigation would touch package source, and even then only additively (new optional kwarg, no behavior change when omitted) |
| Density choice (KDE vs. Gaussian vs. GMM) has no clear winner (§3) | Shipping a "recommended default" the brief expected this investigation to produce | Not really a risk to mitigate — reported as a genuine open question below rather than a gap to close urgently |
| Only 2 datasets, both static/i.i.d. tabular | Generalization claims beyond what was tested | Add a 3rd dataset before any design doc claim gets treated as settled beyond `california`/`diabetes` |

---

## 7. Open questions

**Settled by the probes in this pass:**
- LLR beats single-density typicality — yes, clearly (§3).
- Layer-importance inversion vs. classification — no, penultimate still wins, on the one architecture tested (§3).
- Plain split conformal has zero ranking power — yes, confirmed as designed (§3).
- `fastSPARDA`'s own optimizer randomness explains the resampling instability — no, ruled out by the repeatability check (§3).

**Needs Joel's judgment, not resolvable by more probing alone:**
- Whether a method that (a) is unstable across resamples and (b) doesn't
  currently beat a two-line heteroscedastic-σ baseline on the larger dataset
  is worth shipping as `SpardacusRegressor` at all in its current form, versus
  treating this investigation as having found that the no-conditioning
  design (brief §1.2, "not an option to evaluate") is a harder constraint
  than the brief anticipated.
- `SpardacusRegressor` vs. `SpardacusRegressor`+`mode` naming (brief §1,
  explicitly left open) — this investigation didn't touch forecasting at all,
  so has nothing new to add beyond the brief's own framing of the tradeoff.
- Whether the third probe dataset, the flow comparison, and the
  distance-correlation grouping variant (all skipped here for time) are
  worth doing before or after the instability investigation in the roadmap
  — this doc ordered them after, on the reasoning that they refine a method
  whose core reliability is still in question, but that's a judgment call,
  not a finding.
