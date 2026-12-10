# Distribution shift: damaged images and outside images — design

**Status:** approved by the user 2026-11-30 ("implement the plan with my comments added").
**Origin:** the webinar experiments in `presentation/safetycage-latent-maps/`
(`make_ood_maps.py`, `make_detector_comparison.py`, `make_mlp_head_experiment.py`).
They are a starting point only: this work does **not** try to reproduce the
slide numbers. The slides will be updated from these more rigorous results.

## Intent

The repo so far only measures how well safety cages catch the model's
mistakes on images like those it was trained on. The webinar hinted that
methods behave very differently when the data shifts (SPARDACUS caught noisy
images, Mahalanobis caught images from other datasets). This work makes that
question a proper, reproducible experiment in `experiments/` and a tutorial
notebook in `examples/`.

## Goals

1. **Shifted datasets**, usable by any CIFAR-10-shaped image pipeline:
   - **Damaged CIFAR-10**, built from a fixed subset of the CIFAR-10 test
     split: 1000 images (100 per class, chosen once with seed 0). Six damage
     types, each at five strengths, with CIFAR-10-C's parameters for 32×32
     images (Hendrycks & Dietterich, 2019):

     | Damage | Strength 1 → 5 |
     |---|---|
     | Gaussian noise (std on [0, 1] pixels) | 0.04, 0.06, 0.08, 0.09, 0.10 |
     | Gaussian blur (sigma, pixels) | 0.4, 0.6, 0.7, 0.8, 1.0 |
     | Contrast (scale around image mean) | 0.75, 0.5, 0.4, 0.3, 0.15 |
     | Brightness (added to HSV value) | 0.05, 0.1, 0.15, 0.2, 0.3 |
     | JPEG compression (quality) | 80, 65, 58, 50, 40 |
     | Pixelate (downscale factor) | 0.95, 0.9, 0.85, 0.75, 0.65 |

     Damaged images keep their true labels. Only Gaussian noise is random; its
     draw depends on the run's seed.
   - **Outside datasets** (no CIFAR-10 class), all via torchvision, each
     resized to 32×32 RGB:
     SVHN test (house numbers; far from CIFAR-10), CIFAR-100 test (other
     objects, similar look; near), DTD (Describable Textures Dataset), each
     subsampled to 2000 images (seed 0), plus 1000 uniform random-noise images
     (seed = run seed).
   - All sets are returned as raw CIFAR-10-format arrays (uint8, channel-last
     `(N, 32, 32, 3)`), the format `CIFAR10DataModule._load_data` returns, so
     each pipeline's own `CIFAR10DataModule._transform` turns them into model
     inputs.
2. **Scoring by confusion matrix.** For every image, ground truth is "the
   model's prediction is wrong". For damaged images that comes from the true
   label; outside images have no correct CIFAR-10 class, so every prediction
   counts as wrong. Per (pipeline, method, group) report:
   - counts: true positives (error flagged), false positives (right prediction
     flagged), false negatives (error not flagged), true negatives (right
     prediction not flagged);
   - metrics: recall, specificity, precision, MCC (Matthews correlation
     coefficient), AUROC, plus the model's accuracy on the group and the share
     flagged.
   - Outside groups have no right predictions: only true positives and false
     negatives, recall and share flagged; the rest are reported as not
     applicable (`null`).
   Use `safetycage.utils.metrics` (`calculate_confusion_rates`, `recall`,
   `specificity`, `MCC`) and `SafetyCage.auroc`; add `precision` there if it is
   missing.
3. **Threshold:** each method picks its cut-off with `fit_threshold` on the
   pipeline's clean validation split, maximising MCC (as `run.py` does). That
   one cut-off is applied unchanged to clean test, damaged and outside images.
4. **Pipelines** (both in `experiments/registry.py`):
   - `cifar10`: the existing CNN pipeline, unchanged.
   - `convnext` (new): frozen ImageNet-pretrained ConvNeXt-Tiny
     (`convnext_tiny.fb_in22k_ft_in1k`, timm) + trained head
     768 → 128 (ReLU) → 10. Registered in `PIPELINES` but **excluded from
     `all`** in `run.py` and `shift.py` (it needs the weights file and about an
     hour of feature extraction on first run); must be named explicitly.
5. **Method settings:** the registry's existing defaults in `SAFETYCAGES`
   (user's decision: "what we have used before"), for both `run.py` and the
   shift experiment. LinearProbe is added to `SAFETYCAGES` as `linear_probe`
   with its own defaults.
6. **Repeats:** three seeds (0, 1, 2). The seed sets the Gaussian-noise and
   random-noise draws, `np.random.seed` (SPARDACUS uses the global generator)
   and `torch.manual_seed`. Models (CNN checkpoint, ConvNeXt head) are trained
   once and fixed. Results report mean and standard deviation over seeds.
7. **Shift experiment** `experiments/shift.py`:
   `python -m experiments.shift --pipeline cifar10 convnext --safetycage all --seeds 0 1 2`,
   with `--cage-kwargs` / `--pipeline-kwargs` as in `run.py`. Results go to
   `experiments/shift_results.json` (one record per pipeline, method, seed and
   group) and a generated `experiments/shift_compare.md` (mean ± std). A
   failing method is logged and skipped, not fatal.
8. **Tutorial notebook** `examples/06-distribution-shift/tutorial.ipynb` on
   the **CIFAR-10 CNN**, reusing `CIFAR10DataModule` and `CNNModelModule`
   from `examples/03-cifar10-cnn/`.
9. **Housekeeping:**
   - ConvNeXt weights moved from
     `presentation/safetycage-latent-maps/model.safetensors` to
     `examples/06-distribution-shift/weights/convnext_tiny.fb_in22k_ft_in1k.safetensors`.
   - `.gitignore` gains `presentation/`, `examples/*/weights/`,
     `examples/*/features/` (`examples/*/data/` and `examples/*/*.pt` are
     already ignored).
   - New packages `timm`, `safetensors`, `scikit-image` in the `examples`
     dependency group.

## Non-goals

- Reproducing or comparing against the slide numbers.
- Uncertainty-quantification framing and calibration (discussed, set aside).
- UMAP maps, 3-D views and other presentation figures (they stay in the
  ignored `presentation/` folder).
- Shift experiments for MNIST, XGBoost, activity monitor or regression.
- `SpardacusRegressor`; changes to the methods themselves.

## Anti-goals

- Committing weights, cached features, datasets or checkpoints.
- A notebook that re-explains every step at length.
- Setting cut-offs on test or shifted data.

## Constraints

- Python ≥ 3.13; `uv` for everything.
- ConvNeXt feature extraction at 160×160 is about 30 ms per image on CPU;
  the shifted data adds about 37 000 images to the 45 000 clean ones. Features
  must be cached on disk, per image, so this happens once.
- Registry contract: pipeline factory `(device, **kwargs) ->
  (model_module, data_module)`; `SAFETYCAGES` maps name → `(class, default kwargs)`.
- Commit scope (user's decision): LinearProbe (method, tests, `linearprobe`
  extra, its changelog entry) plus this work. `SafetyCage.eval()`/`summary()`,
  `classifier_metrics`, `utils/results.py`, `SpardacusRegressor` and the
  regression example stay uncommitted, so **new code must not use
  `eval()`/`summary()`**, and committed files must be staged so that unrelated
  uncommitted hunks stay out. No version bump, no PyPI release. Push only when
  the user asks.

## Approaches considered

- **A. ConvNeXt only.** Strong modern model; heavy (weights, timm, long first run).
- **B. Existing CNN only.** Fast, reuses example 03; weak model (71 %).
- **C. Both (chosen).** Shared shifted datasets; the CNN in the notebook and
  both pipelines in the experiment, to see whether findings hold across a
  weak and a strong model.

## Decisions

### Data and splits

- **Clean test = CIFAR-10's own test split** (10 000 images) for both
  pipelines in the shift experiment. Neither model nor any cage is fitted on
  it. The damaged subset is drawn from it.
- `cifar10` pipeline: model and cage splits as they are today (from CIFAR-10's
  training split); the shift experiment uses its `data_val` for the
  threshold and replaces only the test images.
- `convnext` pipeline (torchvision's CIFAR-10 training set is batches 1–5 in
  order):
  - head training: training images 0–19 999;
  - `data_train` (cage fitting): 20 000–29 999, never seen by the head;
  - `data_val` (threshold): 30 000–34 999;
  - `data_test`: CIFAR-10 test split.
- CIFAR-10 is read from `examples/03-cifar10-cnn/data/` (no second
  download). Outside datasets download to `examples/06-distribution-shift/data/`.

### Code layout

```
examples/06-distribution-shift/
  tutorial.ipynb             # CIFAR-10 CNN
  shift_datasets.py          # damage(), damaged_cifar10(), outside_datasets()
  convnext.py                # backbone loading, MLPHead, train_head()
  convnext_modelmodule.py    # ConvNeXtModelModule
  weights/                   # ignored; the .safetensors file
  features/                  # ignored; per-image feature cache
  data/                      # ignored; SVHN, CIFAR-100, DTD
experiments/
  registry.py                # + "convnext" pipeline, + "linear_probe" cage
  shift.py                   # run_shift_experiment(), CLI
  shift_results.json, shift_compare.md
```

### ConvNeXtModelModule

- Input: float images `(N, 3, 32, 32)` in [0, 1] (`CIFAR10DataModule` with
  `normalize=False`); the module upscales to 160×160 and applies ImageNet
  normalisation itself.
- Layers: `"features"` (768 backbone outputs) and `"hidden"` (128 head units;
  pre-ReLU from `_get_pre_activations`, post-ReLU from `_get_activations`).
  Default `selected_layers=["hidden"]`; `last_layer = "logits"`.
- Per-image disk cache of backbone features in `features/` (hash of each
  image's bytes), so subsets and repeats are cache hits.
- Head: AdamW, lr 1e-3, weight decay 1e-2, 40 epochs, batch 256, seed 42;
  saved as `convnext_head.pt` (ignored) and trained on first use if missing.
- Missing weights → clear error naming the expected path and the Hugging Face
  URL https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k.

### Notebook (CIFAR-10 CNN)

Follows `examples/01-mnist/tutorial.ipynb`'s template and its short markdown
style; diverges only where the analysis needs it:

1. Title + two-sentence intro on distribution shift; "what you write" table
   (`shift_datasets.py` new; `cifar10_datamodule.py`, `cnn_modelmodule.py`
   reused from example 03).
2. Setup (template cell).
3. The data: clean CIFAR-10, damaged (one grid: rows = damage types, columns =
   strengths), outside datasets (a few images each).
4. The model: load the example-03 CNN checkpoint.
5. How good is the model?: accuracy on clean images and per damage type and
   strength (one line plot).
6. The methods: MSP, DOCTOR, Mahalanobis, SPARDACUS, LinearProbe with
   registry defaults; `fit()`, then `fit_threshold()` on clean validation (MCC).
7. Results (one seed): confusion-matrix counts and metrics per group in a
   table; recall and specificity against damage strength per method (line
   plots); share caught on outside datasets (bar chart).
8. Short takeaway.

Drop the template's abstain/review scenarios and `results.json` recording.

## Acceptance

- Damage functions: unit tests for shape, dtype, value range, determinism per
  seed, and that strength 5 changes images more than strength 1.
- Outside datasets: tests for format and labels, skipped when the downloads
  are absent.
- Registry tests cover `linear_probe` and `convnext` (skip without weights /
  timm); `run.py --pipeline all` still excludes `convnext`.
- Scoring: a unit test of the per-group confusion-matrix and metrics function
  on hand-made arrays, including an outside group (no right predictions).
- `python -m experiments.shift --pipeline cifar10 --safetycage all --seeds 0 1 2`
  runs end to end; `convnext` run end to end once with the moved weights.
- Notebook runs top to bottom.
- Full test suite passes; docs build passes with `-W`.

## Left to the builder

- Image-processing implementation of each damage (PIL / scipy / numpy), as
  long as it follows the parameters above.
- Feature-cache hashing scheme and file naming.
- Internal structure of `shift.py` and the markdown table layout.
- Plot styling (plain matplotlib, like the existing notebooks).
