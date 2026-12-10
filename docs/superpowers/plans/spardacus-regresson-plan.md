# Brief: `SpardacusRegressor` — a sibling detector for regression and RNN forecasting

**For:** a Claude Code agent already deep in the `safetycage` codebase and the SPARDACUS work.
**Deliverable:** investigation + design doc at `docs/design/spardacus-regressor.md`. **No production code.** Disposable probe scripts in `scratch/` to settle empirical questions are expected.

---

## 1. Scope decisions — already made, do not relitigate

1. **New sibling method, not an extension.** `SpardacusRegressor` (and `SpardacusForecaster`) live *beside* the existing SPARDACUS detector. Do **not** refactor, generalize, or build on top of the classification implementation. Shared plumbing may be lifted into a small common base only where it is genuinely identical; when in doubt, duplicate. Existing classification behaviour must be bit-for-bit unchanged.
2. **No conditioning.** There are no classes in a forecasting model, and quantile-binning `ŷ` into pseudo-classes reintroduces a discretization the method does not need. One global density. This is a design constraint, not an option to evaluate.
3. **Flexible density, not Gaussian.** Drop the multivariate-normal assumption and with it the Mahalanobis/chi-squared route. See §3 for what replaces it.
4. **Forecasting target:** RNN (LSTM/GRU), representation = hidden activation immediately before the output layer.

Open naming question for Joel, not for you to settle: one class with a `mode` flag, or `SpardacusRegressor` + `SpardacusForecaster` as siblings over a shared base. The design should assume the latter and note the cost if it's wrong.

---

## 2. The consequence of dropping conditioning — read this before designing

In classification, error information entered the fit through *two* channels: the class-conditional statistics, and the correct/incorrect SPARDA contrast. Removing conditioning leaves **only the SPARDA contrast**. Everything the detector knows about failure now flows through that single projection.

That raises the stakes on it considerably, and it should shape the whole design:

- The projection has to be fit well, and its stability under resampling becomes a first-order concern, not a diagnostic afterthought.
- A pure typicality score (unconditional density of `h_T`) is now clearly insufficient on its own — it detects *unfamiliar* inputs, which is not the same as *inputs this model gets wrong*. A well-trained model can be reliable in sparse regions and unreliable in dense ones. Say this explicitly in the doc; it is the main risk of the no-conditioning choice.
- The natural fix falls out of §3 below: fit **two** densities in the projected space, not one, and score by likelihood ratio. That restores the discriminative channel without reintroducing classes.

---

## 3. The proposed pipeline

Evaluate this as the primary candidate. It is a proposal, not a specification — if a probe kills a stage, report that.

```
h_T  →  SPARDA projection  →  flexible density pair  →  log-likelihood ratio  →  conformal p-value  →  decision
     (fit on low-err vs           in projected space         = score
      high-err groups)
```

**Stage 1 — failure grouping.** SPARDA needs two groups. Define them by residual magnitude: bottom vs. top quantile of `|r|` on the fit split (e.g. lowest 50% vs. highest 20% — tune it). Note this is *not* the same as reintroducing conditioning: it defines a contrast for fitting the projection, not a partition of the score space at inference. Also evaluate an unthresholded variant that maximizes distance correlation between projected activations and `|r|`; recommend one.

**Stage 2 — SPARDA projection.** Reuse the existing SPARDA implementation unchanged if its interface permits. Its output is a sparse low-dimensional subspace where error-relevant variation concentrates.

**Stage 3 — flexible density.** *This is where the projection earns its keep.* A normalizing flow or KDE over a 256-dim hidden state with realistic calibration data is a bad bet; over the 1–5 dims SPARDA hands you, it is easy and stable. Compare, in the projected space: KDE with bandwidth selection, a small GMM, and a compact flow (MAF/RealNVP). Expect KDE or a small GMM to win at this dimensionality — flows are likely over-engineered here, and that is a fine result to report. Include the Gaussian as the ablation baseline so the value of flexibility is measured, not assumed.

**Stage 4 — score.** Fit densities for both groups; score by **log-likelihood ratio** `log p_high-err(z) − log p_low-err(z)`. Report the single-density typicality score as an ablation so the LLR's contribution is visible.

**Stage 5 — calibration.** Split conformal on the LLR. This is the natural fit once the density is non-Gaussian: there is no closed-form null, and conformal gives distribution-free finite-sample validity from the empirical score distribution. It also preserves the p-value interface the existing SafetyCage exposes, which keeps the two methods interchangeable to a user.

**Stage 6 — decision.** Preserve the existing MCC-on-validation threshold selection so the two detectors behave alike at the boundary.

**Failure definition.** A `FailureSpec` predicate on `(y, ŷ)`: absolute tolerance `|y − ŷ| > τ`, relative tolerance, or worst-q-quantile of residuals as the self-calibrating default when no domain τ exists. Support asymmetric `(τ_lo, τ_hi)` — under- and over-prediction usually carry different cost. This defines the evaluation label and Stage 1's grouping; it is not a conditioning variable.

---

## 4. Regression specifics

- **Representation.** Penultimate activations, as in the classification case. The extraction path should work unchanged; confirm early.
- **The open scientific question.** SPARDACUS found the output layer dominant and earlier layers largely redundant. A scalar regression output carries no self-referential confidence, so the output layer is information-poor here. **Do earlier layers become the dominant signal?** Design and run the layer ablation that answers it: same architecture, vary which layers feed SPARDA, measure detector AUROC, compare the layer-importance profile against the classification case. If it inverts, that is the publishable result and the scientific case for the whole method.
- **Baselines the method must beat.** Predictive `σ` from a heteroscedastic head, deep-ensemble variance, and plain split conformal on `|r|`. If `SpardacusRegressor` cannot beat ensemble variance, report it plainly — do not bury it.
- **Probe datasets.** 2–3 standard tabular regression sets, multiple seeds, error bars.

---

## 5. Forecasting specifics (`SpardacusForecaster`)

**The timestep axis replaces the layer axis.** In the MLP the extra axis was depth, and the finding was "the last layer". An RNN gives a *sequence* `h_1 … h_T`, plus depth if stacked. The forecasting question is **"which timestep in the encoding window carries the failure signal?"** — with the depth question layered on top. This is the direct structural parallel to the prior paper and should be the centrepiece of the forecasting design. Evaluate: `h_T` alone (default), pooled mean/max/last-k, LSTM cell state `c_T` (longer-range, may beat `h_T`), and gate-saturation features (no MLP analogue, speculative, cheap to test).

**Exposure bias — the most likely silent failure.** Hidden states under teacher forcing differ systematically from free-running rollout at deployment. Reference densities fitted on teacher-forced states will be miscalibrated in production and will look fine offline. Make "reference statistics collected under the deployment rollout regime" an explicit tested invariant.

**Exchangeability breaks.** Residuals and hidden states are autocorrelated. Consequences: random train/calibration splits leak — use **temporal splits with an embargo ≥ window length**; effective sample size is far below nominal, so use block bootstrap for any variance estimate; and vanilla split conformal is invalid. Use a sequential calibrator: adaptive conformal inference (Gibbs & Candès, NeurIPS 2021), EnbPI (Xu & Xie, ICML 2021), or conformal PID (Angelopoulos, Candès & Tibshirani, NeurIPS 2023).

**Two detectors, not one.** Pointwise ("don't trust this forecast") is the pipeline above. Sequential ("the model has decayed") is new and is the higher-value addition: under exchangeability conformal p-values are uniform, so a betting martingale on the p-value stream gives an anytime-valid drift test with no fixed sample size. **Read Vovk, *Retrain or not retrain: Conformal test martingales for change-point detection* (COPA 2021) first** — it is the closest existing work; position against it rather than reinvent it. Compare against CUSUM / Page-Hinkley on the same stream.

Also design the **diagnostic that separates the two**: atypical `h_T` with a flat martingale = hard sample; atypical `h_T` with a growing martingale = drift. The user action differs completely (flag vs. retrain), so the framework should say which it is.

**Non-stationarity of the reference density.** Even without true drift, the hidden-state distribution moves with season and regime. Rolling or EWMA re-fitting is needed, and there is a real tension — adapt fast enough to track benign seasonality, stay sensitive to genuine decay. Name the tension and propose a defensible default; do not paper over it. Note that with conditioning ruled out, regime-conditioning is not available as the escape hatch, which makes the adaptation rate the only lever.

**Multi-horizon.** Score becomes a function of `h`; expect power to decay with horizon and report the curve. Per-horizon calibration is required. Joint coverage across horizons needs Bonferroni or a copula — recommend one.

---

## 6. Evaluation

- Risk–coverage curves and AURC (error vs. coverage as flagged samples are rejected); AUROC/AUPR on the `FailureSpec` label; MCC at the selected threshold.
- Forecasting: temporal splits with embargo throughout, rolling-origin backtest, per-horizon detector AUROC and risk–coverage.
- Drift detector: detection delay vs. false-alarm rate on injected synthetic drift (level shift, variance change, changed dynamics).
- Baselines: predictive `σ`, ensemble spread, plain split conformal, residual-CUSUM, and an input-space (not hidden-state) drift detector. If input-space drift detection matches the hidden-state version, the hidden state is not earning its keep — say so.
- Ablations that must be reported: Gaussian vs. flexible density; single-density typicality vs. LLR; `h_T` vs. pooled vs. `c_T`; layer/timestep importance profile.

---

## 7. Hand back

1. `docs/design/spardacus-regressor.md` — the design doc.
2. Class/protocol sketches with signatures for `SpardacusRegressor` and `SpardacusForecaster`, plus an explicit statement of what (if anything) is shared with the classification path and why that sharing is safe.
3. Probe results with error bars, including the negative ones.
4. Prioritized roadmap, each item independently shippable, with the smallest first increment identified.
5. Risk register: what could sink each stage, and the cheapest experiment that finds out early.
6. Open questions separating what the probes settled from what needs Joel's judgement.

## 8. Working rules

- Reference actual code with file and line for every recommendation about the repo.
- Probes are disposable and live in `scratch/`. Do not touch package source.
- Mark every empirical claim with the experiment backing it; mark everything else as hypothesis.
- Do not invent citations.
- Check in before committing to the pipeline in §3 if a probe contradicts it.
