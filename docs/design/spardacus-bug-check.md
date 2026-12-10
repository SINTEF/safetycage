# SPARDACUS bug check

**Main takeaway:** both reported bugs are real. I reproduced them on the forest cover-type dataset. Bug 2 turned out bigger than reported on the hidden layer (about 37% short, not 8–17%). I also found a **third bug**: the distance function can return NaN (not a number) or infinity, which stops the direction search for some classes.

All references are to `src/safetycage/methods/spardacus.py`. No source code was changed.

---

## Notation (reintroduced)

| Symbol / term | Meaning |
|---|---|
| *i* | one class, e.g. "aspen" (class 4 in cover-type) |
| activation | the numbers a network layer outputs for one input (its internal "fingerprint" of that input) |
| "correct" group for *i* | training examples the model predicted as *i*, and that really are *i* |
| "wrong" group for *i* | training examples that ended up wrong for class *i* (the bug is about which ones) |
| β (beta) | a **direction**: a unit-length vector. We project each activation onto β, which turns it into one number |
| W² | squared **Wasserstein distance**: how far apart two piles of numbers are. Think of it as how much sand you must move, and how far, to reshape one pile into the other. Bigger means the correct and wrong groups are easier to tell apart |
| fastSPARDA | the routine that searches for the β with the largest W² (gradient climbing, starting from the best of 100 random directions) |

---

## Bug 1: wrong grouping (confirmed)

**What the code does** (`spardacus.py:131–143`, then `_get_class_activations` at 159–166):

```python
mask = y_pred == y            # was the model right?
y_incorrect = y[~mask]        # the TRUE labels of the wrong examples
... layer_activations[y_incorrect == class_index]   # grouped by TRUE class
```

So the "wrong" group for aspen is **"truly aspen, but the model said something else."**

**What the paper and the rest of the code expect:** at test time, `SafetyCage.eval` and `fit_threshold` call `predict(x, y_pred)` (`safetycage.py:243`, `:381`). So a new sample is judged by the class the model **predicted**. The "wrong" group should therefore be **"the model said aspen, but it was something else."**

**Everyday example:** you want to know when a smoke alarm's "fire!" is a false alarm. The right reference is *past times the alarm said "fire!" and there was no fire* (say, burnt toast). The code instead uses *past fires the alarm missed*. Those two groups do not overlap at all.

**Evidence on cover-type** (a small network with one 64-unit hidden layer, 80% accuracy on the safety-cage half):

| class | true = *i*, wrong (what the code uses) | predicted = *i*, wrong (paper) | overlap |
|---|---:|---:|---:|
| spruce/fir | 25 243 | 19 538 | 0 |
| lodgepole | 20 452 | 28 928 | 0 |
| ponderosa | 3 071 | 5 210 | 0 |
| cottonwood/willow | 794 | 246 | 0 |
| aspen | 3 507 | 620 | 0 |
| douglas-fir | 3 870 | 3 581 | 0 |
| krummholz | 2 548 | 1 362 | 0 |

The overlap is always zero, and that is guaranteed: an example that is truly *i* and predicted *i* is correct by definition. So the cage learns "wrong" from a completely different set of examples than the ones it is later asked to judge. The "correct" group has no such problem, because there the true and predicted labels are the same.

**Fix:** group the wrong examples by the predicted label. For example, pass `y_pred[~mask]` (as one-hot vectors when `use_onehot_encoder` is on) instead of `y_incorrect` to `_get_class_activations`.

---

## Bug 2: the direction search stops short (confirmed, and bigger than reported)

**What goes wrong** (`l1SPARDA`, `spardacus.py:773–855`). In Python, `a = b` does not copy an array. Both names point to the **same** array, so changing one changes the other.

```python
beta = beta0              # 773: no copy
last_beta = beta          # 780: meant as a "save point", but it is the SAME array
beta += step_size * grad  # 835: changes the array in place, so the save point changes too
beta /= beta_norm         # 846: also in place
...
if cost < last_cost:
    beta = last_beta      # 853: "undo"... but last_beta has already been changed
    break
```

This causes two problems:

1. **The undo does nothing.** When a step makes things worse, the code tries to go back to the save point. The save point was overwritten, so it keeps the bad direction. It also reports the old, better score, so nothing looks wrong. Then it stops.
2. **Backtracking stacks up instead of retrying.** Each retry with a smaller step should start again from the save point. Instead it adds to wherever the last failed try ended up.

**Everyday example:** hiking uphill in fog. You stick a flag where you stand and take a step. If the step goes downhill, you walk back to the flag. Here the flag is tied to your belt, so "walk back to the flag" means "stay where you are". You end the hike on the downhill step.

**Evidence on cover-type.** Same start direction both times; "fixed" means I copied the array at 773 and 780 and made each retry start from the save point:

| layer | class | correct / wrong examples | W² original | W² fixed | shortfall |
|---|---|---|---:|---:|---:|
| hidden | cottonwood/willow | 579 / 246 | 8.71 | 13.89 | **37.3%** |
| hidden | aspen | 1240 / 620 | 9.07 | 14.27 | **36.4%** |
| hidden | douglas-fir | 3999 / 3581 | ∞ | ∞ | blocked by Bug 3 |
| hidden | krummholz | 4000 / 1362 | 24.25 | 24.28 | 0.1% |
| output | all four classes | — | — | — | 0.0% (or Bug 3) |

- The report's claim that the **output layer is unaffected** holds.
- The claim that the **hidden layer is affected** holds. How big the effect is depends on the trained model: I saw about 37% on two classes, while the report saw 8–17% with its own model.
- On made-up Gaussian data the gap was 0–0.1%. So the bug mostly shows up with real, uneven activations where some climbing steps fail.

**Fix:** `beta = np.array(beta0, dtype=float)` at 773, `last_beta = beta.copy()` at 780, and `beta = last_beta + step_size * grad` at 835.

---

## Bug 3 (new): the distance can come out as NaN or infinity

**What goes wrong** (`projectedWasserstein`, `spardacus.py:953–976`). The function walks through two sorted lists together by adding `1/n` and `1/m` over and over. Small rounding errors pile up, and for some list sizes the walk goes one step past the end. The code then uses `float('inf')` as the value. That gives ∞, or ∞ − ∞ = NaN.

**Everyday example:** you measure a 1-metre table by laying down 3 000 small rulers, each rounded slightly. By the end you think you are just short of the edge, take one more step, and fall off.

**Evidence:**

- For list sizes between 3 000 and 4 000, **63 size pairs** gave a non-finite distance. Examples: (3140, 3000) and (3175, 3000).
- For douglas-fir (3999 correct, 3581 wrong), every direction scored ∞.
- When every candidate scores NaN, `randomProjectionSearch` returns `best_beta = np.nan`. That is a plain number instead of a direction, so the next step crashes. With a 4000-example cap, my first run crashed this way.

**Fix:** walk through the lists with whole-number counters instead of adding fractions. Or compute W² directly: on a shared grid of quantiles (evenly spaced points from 0 to 1 that split each sorted list into equal shares), look up both lists' values and average the squared differences. Either way, the index can never run past the end.

---

## Smaller issue found along the way

- `fastSPARDA` line 677: `n, d = X_samples.reshape(-1), X_samples.shape[1]` makes `n` an array, not a count. `reshape(-1)` flattens the whole matrix, so `n` holds every value in `X_samples` (samples × features elements); the intended line is `n, d = X_samples.shape`. It is only used in the cross-validation branch (when more than one `lambdas` value is passed), and that branch has other broken slicing as well (`X_samples[1:(x_foldindex-1) (x_foldindex+x_foldsize):n]` is not valid indexing). The default path never runs it.

## How to reproduce

The scripts are in the session scratchpad (`bug2.py`, `covtype.py`, `covtype3.py`, `nan.py`). They train an sklearn neural network (`MLPClassifier`, one hidden layer of 64 units) on 60 000 examples from one half of cover-type. They then compare the original and fixed `l1SPARDA` from the same starting direction. Run them with `uv run --extra spardacus python <script>`.

---

# Further issues (second pass)

**Main takeaway:** besides the three bugs above, SPARDACUS has six more confirmed failures: crashes, state that leaks between fits, and results that change from run to run. It also has a few design weak spots that affect speed or how trustworthy the reported numbers are. Bugs 2 and 3 are fixed in the working tree; Bug 1 is still open.

"Confirmed" means I ran a small script and saw the failure. "From reading" means I found it in the code but did not run it.

## A. Confirmed bugs

| # | Where | What happens | Everyday picture | Suggested fix |
|---|---|---|---|---|
| A1 | `randomProjectionSearch` | A layer with **one feature** (e.g. a single output unit) crashes: `IndexError: invalid index to scalar variable`. With one dimension, `multivariate_normal.rvs` returns a plain number, not an array, so `beta[0]` fails. | Asking for "the first item" from something that is a number, not a list. | Use `rng.standard_normal(d)`, which always returns an array. |
| A2 | `__init__` / `flag` | If `s_statistic_source` is not given, `fit()` and `predict()` run silently and return `inf` for every sample, then `flag()` crashes with `UnboundLocalError`. | A form that accepts a blank field and only complains three steps later. | Check the value in `__init__` and raise a clear `ValueError` unless it is `"correctly"` or `"incorrectly"`. |
| A3 | `CauchyCombinationTest` | Passing `cauchy_weights_per_layer` as a **NumPy array** crashes, because `weights == []` compares element by element instead of checking for emptiness. | | `if weights is None or len(weights) == 0:` |
| A4 | `fit` (`layer_params`) | The dictionary is created with class **indices** as keys (`0, 1`) but filled with class **labels** (`"aspen"`), so it ends up with both: `[0, 1, 'aspen', 'spruce']`, half of them empty. | Two folders per customer, one by number and one by name, with only one ever used. | Create it with the labels: `{label: {} for label in self.classes.values()}`. |
| A5 | `fit` | `unreliable_classes` is never cleared, so a class marked unreliable in one fit **stays** unreliable after a re-fit, even with new data, and its p-values stay NaN. | A "do not use" sticker that survives repairs. | Reset `self.unreliable_classes = set()` at the start of `fit()`. |
| A6 | `fastSPARDA` with more than one `lambdas` value | Crashes with `TypeError: 'int' object is not callable`. The cross-validation slicing was carried over from MATLAB (1-based indexing, and `a (b)` written where it meant two ranges joined together). | | Either rewrite it properly (e.g. with `sklearn.model_selection.KFold`) or remove the `lambdas` option. |
| A7 | whole method | **Not reproducible**: two identical fits on the same data gave p-values differing by up to 0.0017. The random sources are `randomProjectionSearch` (SciPy's global random state), `GaussianMixture()` (no `random_state`) and the 1-million-point Monte Carlo sampling. | Re-weighing the same bag of flour and getting a slightly different number. | Add a `random_state` parameter and pass it to every random step. |

## B. Results-reporting risks (from reading)

- **B1. Unreliable classes disappear from the metrics.** When a class is marked unreliable, all of its samples get NaN p-values. `SafetyCage.eval` (`safetycage.py:385–387`) then drops NaN rows before computing area under the receiver operating characteristic curve (AUROC), kept accuracy, and so on. The reported numbers therefore describe only the classes the cage could handle. That can make the cage look better than it is in use, where those samples still arrive. Suggestion: report how many samples were dropped (and from which classes) next to every metric, or count them as "not flagged".
- **B2. p-values are calibrated to a fitted model, not to the data.** `_compute_log_pdfs` draws 1,000,000 points from each fitted Gaussian mixture model (GMM) and builds the empirical cumulative distribution function (ECDF) from those draws. If the GMM fits the real projected values poorly, the p-values are off and nothing reports it. Suggestion: build the ECDF from the real (held-out) training statistics, or at least compare the two.
- **B3. "Too few samples" only warns.** `_fit_gaussian_mixture` warns when there are fewer than `minimum_sample_size` samples but fits anyway. A GMM with up to 3 components on, say, 5 points with 2-fold cross-validation (fitting on half the data and scoring on the other half, then swapping) is unstable. Suggestion: treat it like the other failure cases, so the class is marked unreliable and `None` is returned.

## C. Speed and code quality (from reading)

- **C1. `predict` is a per-sample Python loop** that calls `score_samples` and the ECDF once per sample, per layer. Grouping samples by predicted class and making one call per class would be much faster on large test sets.
- **C2. The gradient in `l1SPARDA` is still a pure-Python walk** over all n + m sorted values, repeated for up to 1000 iterations. It also uses the same step-by-step `1/n` adding as old Bug 3 (it clamps the index, so it cannot crash, but the weights drift slightly). The integer step-point grid now used in `projectedWasserstein` can compute the gradient in one vectorized line, which is faster and matches the cost exactly.
- **C3. 1,000,000 Monte Carlo draws per GMM**, per class and per layer, are slow and memory-heavy. 10⁵ is usually plenty for an ECDF (and B2 would remove the draws entirely).
- **C4. Console output uses `print`.** `l1SPARDA` prints progress every 100 iterations by default (`print_update_default = 100`) and prints "failed to converge" instead of warning. Use `warnings.warn` (or `logging`), and default progress printing to off.
- **C5. Small leftovers:** `step_size = learning_rate / np.sqrt(iter_val)` at line 783 is overwritten before use (dead code). `1 - cauchy.cdf(C)` loses precision for large `C`; `cauchy.sf(C)` (the "survival function", i.e. 1 − CDF computed accurately) is the safe form.

## Suggested order

1. **Bug 1** (grouping by predicted class): the biggest effect on what the cage measures.
2. **A2, A5, A1, A3**: cheap fixes that remove crashes and stale state.
3. **A7** (reproducibility) and **B1** (report dropped samples): both needed before trusting comparison numbers.
4. **C1, C2**: speed.
5. **A6, B2, B3**: need a design decision (remove or rebuild cross-validation, and how to calibrate).

---

# B2 and B3: proposed fixes

## B2. What the p-values should be

**Main takeaway:** the p-value should be computed from **real, held-out correctly classified samples** (an *empirical* or *conformal* p-value), not from 1,000,000 points drawn from a fitted model. That makes it mean what it says ("p ≤ 0.05 flags about 5% of correct predictions") for every class, removes the exact zeros, and drops the slow sampling step.

### Notation (reintroduced)

| Symbol | Meaning |
|---|---|
| *z* | a sample's activation projected onto the direction β: one number |
| f₀, f₁ | the fitted densities (Gaussian mixture models, GMMs) of *z* for **correct** and **incorrect** training samples of the predicted class |
| s(*z*) = ln f₁(*z*) − ln f₀(*z*) | the score: large means "looks more like the wrong group" |
| H₀ | the null hypothesis: "this prediction is correct" |
| p-value | the chance a **correct** prediction gets a score at least this large. Small means suspicious |

### What the code does now

For each class and layer, `_compute_log_pdfs` draws 1,000,000 values from f₀ (the fitted model of correct samples), scores them, and builds an empirical cumulative distribution function (ECDF) from those scores. A new sample's p-value is the fraction of those 1,000,000 synthetic scores that are larger than its own score.

That is only right if f₀ describes the real correct samples well. A mixture of at most 3 bell curves often does not, especially for small classes.

**Everyday picture:** you want to know whether 39 °C is an unusually high temperature for a healthy person. Today's code asks a **formula** for "healthy temperatures" to generate a million fake readings and compares against those. If the formula is slightly off, the answer is off. The proposal compares against a **pile of real readings from healthy people** you kept aside.

### Measured on cover-type (one 64-unit hidden layer, all fixes so far applied)

Share of **correct** test predictions that get p ≤ α. A well-calibrated p-value gives exactly α.

| class | correct test samples | α = 0.01 | α = 0.05 | α = 0.10 |
|---|---:|---:|---:|---:|
| spruce/fir | 5419 | 0.010 | 0.056 | 0.103 |
| lodgepole | 8340 | 0.009 | 0.044 | 0.096 |
| ponderosa | 1041 | 0.012 | 0.046 | 0.090 |
| cottonwood/willow | 43 | 0.023 | 0.070 | 0.163 |
| aspen | 84 | 0.060 | 0.083 | 0.143 |
| douglas-fir | 367 | 0.033 | **0.120** | **0.226** |
| krummholz | 536 | 0.021 | 0.093 | 0.153 |
| all | 15830 | 0.011 | 0.052 | 0.103 |

The large classes are well calibrated, so the overall average looks fine. The smaller classes are flagged up to **2.4× too often** (douglas-fir: 12% instead of 5%). Douglas-fir is equally off on its own training samples (12.4%), so the cause is the GMM not fitting the real shape (a model error), not overfitting. Cottonwood/willow shows overfitting instead: 1.4% on its training samples, 7.0% on test.

### Why it matters even though the threshold is tuned afterwards

- **One threshold is shared by all classes.** If class A's p-values are inflated and class B's are deflated, the same threshold flags them at different rates. Ranking across classes, and therefore AUROC (area under the receiver operating characteristic curve), suffers.
- **Combining layers assumes valid p-values.** Fisher's method and the Cauchy combination test are only correct when each layer's p-value is uniform (evenly spread between 0 and 1) for correct predictions.
- **Exact zeros.** `1 - ECDF` can be exactly 0 (it happened once here). Fisher's method then takes log 0 = −∞, so one layer overrides all the others.

### Proposal: split-conformal p-value

1. For each predicted class, split its **correct** training samples into a *fit* part (e.g. 70%) and a *calibration* part (30%). The incorrect samples are all used for fitting.
2. Fit β, f₀ and f₁ on the fit part only (as now).
3. Score the calibration samples: s₁, …, sₙ.
4. For a new sample with score s:

   **p = (1 + number of calibration scores ≥ s) / (n + 1)**

For `s_statistic_source = "incorrectly"`, use incorrect calibration samples and count scores ≤ s.

**Properties:**
- If a new correct prediction is drawn like the calibration ones, then P(p ≤ α) ≤ α **for any shape of data**. The guarantee does not depend on the GMM fitting well; a poor GMM only makes the score less sharp, it no longer makes the p-value lie.
- p is never 0 (smallest value 1/(n+1)), so Fisher and Cauchy behave.
- No 1,000,000-point sampling (also removes C3).

**Cost and options:**
- Small classes lose 30% of their fitting data (cottonwood/willow: 579 → ~405 correct samples). To avoid that, use **cross-fitting** instead: split into K folds (say 5), fit on K − 1, score the held-out fold, and repeat. Every correct sample then gets a held-out score, but fitting takes about K times longer.
- Do **not** score the same samples the GMMs were fitted on. Those scores are biased low (the model "knows" them), which makes new correct predictions look suspicious. That is exactly the cottonwood/willow pattern above.
- This changes `fit()` results and the stored `layer_params` (they would store calibration scores instead of ECDF objects). Saved cages would need re-fitting.

**Recommendation:** split-conformal with `calibration_fraction=0.3` as a parameter. Add cross-fitting later only if small classes suffer. I could not confirm which variant the original paper (Johnsen & Remonato, 2025) specifies, so it is worth a check before changing the method's definition.

---

## B3. What to do when there are too few samples

**Main takeaway:** make the rule consistent and simpler. Below a hard minimum, mark the class unreliable (as the other failure cases already do). Above it, let the sample size limit how complex the GMM may be, and choose the number of components by Bayesian information criterion (BIC) on all the data instead of 2-fold cross-validation.

### The problem today

- With fewer than `minimum_sample_size` (default 10) samples, `_fit_gaussian_mixture` **only warns** and fits anyway.
- It tries 1, 2 and 3 components with 2-fold cross-validation, so each fit sees only **half** the samples. Five samples become 2–3 per fit, and a 3-component mixture has 8 numbers to estimate (3 means, 3 variances, 2 weights) from 2–3 points.
- The result is either a crash handled later, a NaN score, or a "successful" fit that is nonsense, depending on luck.
- **Everyday picture:** drawing a three-humped curve through three dots. It always "works", and it means nothing.

### Proposal

1. **Hard minimum → unreliable.** If n < `minimum_sample_size`, warn, add the class to `unreliable_classes`, and return `None`, the same path as "all fits failed". The behavior is predictable, and B1 (report dropped samples) makes it visible in the metrics.
2. **Cap the components by sample size.** Allow k components only if there are at least ~10 samples per component: `k_max = min(3, n // 10)`. So 10–19 samples give 1 Gaussian, 20–29 give up to 2, and 30 or more give up to 3.
3. **Pick k by BIC on all samples, no cross-validation.** BIC already penalizes extra components, so cross-validating it adds instability and halves the data for no benefit. Fit k = 1 … k_max with `GaussianMixture(n_components=k, random_state=...)` and keep the lowest BIC. This is the standard approach in scikit-learn's own examples, and it removes the "some BIC scores are NaN" branches.
4. **Guard against zero spread.** If all projected values are (almost) identical, e.g. dead ReLU units (activations stuck at 0), a Gaussian collapses to a spike with huge density. Treat a near-zero standard deviation like too few samples (unreliable), or set `reg_covar` (the small amount scikit-learn adds to every variance) relative to the data's scale.

**Effect:** the warning paths in `_fit_gaussian_mixture` shrink to one ("too few samples / degenerate → unreliable"), the function gets shorter and faster, and every class gets either a sensible model or an explicit "unreliable" mark.

---

## Also noticed: saved SPARDACUS cages lose their settings

`save_cage` does not store `s_statistic_source`, `test_type_between_layers` or `cauchy_weights_per_layer`, and `load_cage` rebuilds the cage without them. Before the new default, a loaded SPARDACUS cage had `s_statistic_source=None` and returned `inf` for every sample. Now it gets `"correctly"`, which is right only if it was fitted that way. A cage fitted with `"incorrectly"` would crash in `predict`, because its `ecdf_correct` is `None`. Fix: save and restore these three settings (`RED` already overrides `save_cage`/`load_cage` in the same way).

---

## What the paper itself specifies (checked against the PDF)

Source: Johnsen & Remonato, "SPARDACUS SafetyCage", PMLR 265 (2025), section 2 and the training algorithm in the appendix.

| Topic | Paper says | Consequence for us |
|---|---|---|
| Grouping (Bug 1) | "Pᵢ = {k \| ŷ(xₖ) = i}: Extract samples **predicted** to belong to class i", then split into correct and incorrect | The Bug 1 fix **restores** the paper's method. |
| Density model | "Estimate f as GMM from the samples along β̂" (chosen "due to its flexibility and computational efficiency") | Nothing about the number of components, BIC or cross-validation. The current 1–3 components / BIC / 2-fold cross-validation is **this package's choice**, so B3 does not change the method. |
| p-values (B2) | Draw Q samples from the fitted GMM (Monte Carlo, Q = 1 million in the experiments), build the ECDF of the statistic, p = 1 − ECDF | The current code **is** the paper's method. The conformal p-value would be a **departure**, so it should be opt-in, not the default. |
| Direction | fastSPARDA with λ = 0 | Matches the default `lambdas=[0]`. |
