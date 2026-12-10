# Distribution Shift Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how safetycage methods behave on damaged CIFAR-10 images and on images from other datasets, as an experiment (`experiments/shift.py`, CNN + ConvNeXt pipelines, 3 seeds) and a tutorial notebook (CIFAR-10 CNN).

**Architecture:** `examples/06-distribution-shift/shift_datasets.py` builds shifted image sets in raw CIFAR-10 format; each pipeline's `CIFAR10DataModule._transform` turns them into model inputs. A new ConvNeXt pipeline (frozen backbone + trained head, per-image feature cache) joins `experiments/registry.py`. `experiments/shift.py` fits each cage, picks its threshold on clean validation (MCC), applies it to every group and records confusion-matrix counts and metrics.

**Tech Stack:** Python ≥ 3.13, uv, numpy, PyTorch, torchvision, timm, safetensors, scikit-image, Pillow, pytest, Jupyter.

**Spec:** `docs/superpowers/specs/2026-11-30-distribution-shift-design.md`

## Global Constraints

- Python ≥ 3.13; run everything with `uv run` from the repo root. Tests: `uv run pytest`.
- New packages `timm`, `safetensors`, `scikit-image` go in `[dependency-groups] examples`, never in `[project.optional-dependencies]`.
- New code must **not** call `SafetyCage.eval()`/`summary()` or import `safetycage.utils.results` / `classifier_metrics` (these stay uncommitted).
- The working tree holds unrelated uncommitted work. Commit only the files/hunks a task names. For a file with foreign hunks (`CHANGELOG.md`, `experiments/run.py`), stage only your hunk: `git diff <file> > /tmp/x.patch`, edit the patch down to your hunk, `git apply --cached /tmp/x.patch`. Check `git diff --cached` before each commit. Never `git add -A` / `git add .`.
- Commit messages: plain, no `Co-Authored-By` line, no mention of Claude. No push, no version bump, no release.
- Never commit weights, features, datasets or `.pt` checkpoints.
- Seeds for experiments: 0, 1, 2. Fixed subset/sample seed: 0. ConvNeXt head seed: 42.
- Damage parameters (strength 1→5), verbatim from the spec:
  - `gaussian_noise` std: 0.04, 0.06, 0.08, 0.09, 0.10
  - `gaussian_blur` sigma: 0.4, 0.6, 0.7, 0.8, 1.0
  - `contrast` scale: 0.75, 0.5, 0.4, 0.3, 0.15
  - `brightness` added to HSV value: 0.05, 0.1, 0.15, 0.2, 0.3
  - `jpeg` quality: 80, 65, 58, 50, 40
  - `pixelate` factor: 0.95, 0.9, 0.85, 0.75, 0.65
- Outside sets: SVHN test, CIFAR-100 test, DTD — 2000 images each (seed 0); random noise — 1000 images (run seed).
- Weights path: `examples/06-distribution-shift/weights/convnext_tiny.fb_in22k_ft_in1k.safetensors`; download URL https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k.
- CIFAR-10 is read from `examples/03-cifar10-cnn/data/`; outside datasets download to `examples/06-distribution-shift/data/`.

## Review Focus

1. **Outside groups have no right predictions** → per-group scoring must return counts and recall without dividing by zero, and `null` for specificity, precision, MCC and AUROC (Task 5 test `test_score_group_all_wrong`).
2. **Missing ConvNeXt weights** → a `FileNotFoundError` naming the expected path and the Hugging Face URL, not a timm stack trace (Task 6 test `test_load_backbone_missing_weights_message`).
3. **Feature cache with subsets and repeats** → asking for features of a subset of already-seen images, or the same images in a new process, must not recompute (Task 6 test `test_cache_hits_for_subset_and_new_instance`).
4. **One method fails** (e.g. a singular covariance in Mahalanobis) → logged, the sweep continues with the remaining methods and seeds (Task 8 test `test_failing_cage_is_skipped`).
5. **Re-running a combination** → replaces its records in `shift_results.json` instead of duplicating them (Task 5 test `test_upsert_replaces_same_key`).

---

### Task 1: Commit LinearProbe and register it

**Files:**
- Commit as is: `src/safetycage/methods/linear_probe.py`, `tests/test_linear_probe.py`, `docs/api/methods.md` (LinearProbe section only), `pyproject.toml` (`linearprobe` extra hunk), `uv.lock`, `CHANGELOG.md` (LinearProbe entry hunk only)
- Modify: `experiments/registry.py` (`SAFETYCAGES`)
- Test: `tests/test_experiments_registry.py`

**Interfaces:**
- Produces: `SAFETYCAGES["linear_probe"] == (LinearProbe, {})`.

- [ ] **Step 1: Write the failing test** in `tests/test_experiments_registry.py`:

```python
def test_linear_probe_is_registered():
    from experiments.registry import SAFETYCAGES
    from safetycage.methods.linear_probe import LinearProbe
    cls, kwargs = SAFETYCAGES["linear_probe"]
    assert cls is LinearProbe and kwargs == {}
```

- [ ] **Step 2: Run** `uv run pytest tests/test_experiments_registry.py::test_linear_probe_is_registered -v`. Expected: FAIL (`KeyError: 'linear_probe'`).
- [ ] **Step 3: Import `LinearProbe` in `experiments/registry.py` and add `"linear_probe": (LinearProbe, {})` to `SAFETYCAGES`.**
- [ ] **Step 4: Run** `uv run pytest tests/test_experiments_registry.py tests/test_linear_probe.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** the listed files, staging `CHANGELOG.md` with only the `## Unreleased` / `### Feature` heading and the LinearProbe bullet (not `eval()`/`summary()` or `SpardacusRegressor`). Check `git diff --cached` shows no `eval`, `summary`, `SpardacusRegressor` or `classifier_metrics`. Message: `Add LinearProbe safety cage and register it for experiments`.

### Task 2: Housekeeping (ignore rules, weights, dependencies)

**Files:**
- Modify: `.gitignore` (append), `pyproject.toml` (`[dependency-groups] examples`), `uv.lock`
- Move: `presentation/safetycage-latent-maps/model.safetensors` → `examples/06-distribution-shift/weights/convnext_tiny.fb_in22k_ft_in1k.safetensors`

- [ ] **Step 1: Append to `.gitignore`** under a `# Distribution-shift example` comment: `presentation/`, `examples/*/weights/`, `examples/*/features/`.
- [ ] **Step 2: Move the weights** with `mkdir -p examples/06-distribution-shift/weights && mv presentation/safetycage-latent-maps/model.safetensors examples/06-distribution-shift/weights/convnext_tiny.fb_in22k_ft_in1k.safetensors`.
- [ ] **Step 3: Verify ignores.** Run `git check-ignore -v examples/06-distribution-shift/weights/convnext_tiny.fb_in22k_ft_in1k.safetensors presentation/deck-source/build.js` — both lines print a matching rule. `git status --short | grep presentation` prints nothing.
- [ ] **Step 4: Add `"timm>=1.0"`, `"safetensors>=0.4"`, `"scikit-image>=0.24"` to the `examples` group**, then `uv lock && uv sync --all-extras --group examples`. Expected: resolves; `uv run python -c "import timm, safetensors, skimage"` exits 0.
- [ ] **Step 5: Commit** `.gitignore`, `pyproject.toml`, `uv.lock` (after Task 1 the only `pyproject.toml` change left is the `examples` group). Message: `Ignore presentation, weights and feature caches; add example deps for distribution shift`.

### Task 3: Damaged CIFAR-10

**Files:**
- Create: `examples/06-distribution-shift/shift_datasets.py`
- Test: `tests/test_shift_datasets.py` (put `examples/06-distribution-shift` on `sys.path` at the top, as other example tests do)

**Interfaces:**
- Produces:
  - `DAMAGES: dict[str, tuple[float, ...]]` — the six damage names → five parameters (Global Constraints).
  - `damage(images: np.ndarray, kind: str, strength: int, seed: int = 0) -> np.ndarray` — `images` uint8 `(N, 32, 32, 3)`; `strength` in 1..5; returns uint8 same shape. `seed` only affects `gaussian_noise`.
  - `fixed_subset(y: np.ndarray, per_class: int = 100, seed: int = 0) -> np.ndarray` — sorted indices, `per_class` per label.
  - `damaged_cifar10(x_test: np.ndarray, y_test: np.ndarray, seed: int = 0) -> dict[str, tuple[np.ndarray, np.ndarray]]` — keys `f"{kind}/{strength}"` (30 keys), values `(images uint8 (1000, 32, 32, 3), labels int64 (1000,))` on `fixed_subset(y_test)`.

Implementation notes: work in float [0, 1]; output `np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)`. Noise: `x + rng.normal(0, std, x.shape)`, `rng = np.random.default_rng(seed)`. Blur: `skimage.filters.gaussian(img, sigma=s, channel_axis=-1)`. Contrast: per image `(x - mean) * c + mean`, mean over height, width and channels. Brightness: `skimage.color.rgb2hsv`, add to V, clip, `hsv2rgb`. JPEG: PIL save to `BytesIO` with `quality=q`, reload. Pixelate: PIL resize to `int(32 * f)` with `Image.BOX`, back to 32 with `Image.BOX`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_damage_keeps_format(): # every kind, strength 1 and 5
    x = np.random.default_rng(0).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    for kind in DAMAGES:
        for s in (1, 5):
            out = damage(x, kind, s)
            assert out.shape == x.shape and out.dtype == np.uint8

def test_stronger_damage_changes_more():
    x = cifar_like_images()  # 8 smooth random images, helper in the test file
    for kind in DAMAGES:
        d1 = np.abs(damage(x, kind, 1).astype(int) - x).mean()
        d5 = np.abs(damage(x, kind, 5).astype(int) - x).mean()
        assert d5 > d1, kind

def test_noise_depends_on_seed_only():
    assert np.array_equal(damage(x, "gaussian_noise", 3, seed=1), damage(x, "gaussian_noise", 3, seed=1))
    assert not np.array_equal(damage(x, "gaussian_noise", 3, seed=1), damage(x, "gaussian_noise", 3, seed=2))
    assert np.array_equal(damage(x, "jpeg", 3, seed=1), damage(x, "jpeg", 3, seed=2))

def test_damage_rejects_bad_input():
    with pytest.raises(ValueError): damage(x, "fog", 1)
    with pytest.raises(ValueError): damage(x, "jpeg", 6)

def test_fixed_subset_is_balanced_and_stable():
    y = np.repeat(np.arange(10), 1000)
    idx = fixed_subset(y)
    assert len(idx) == 1000 and np.all(np.bincount(y[idx]) == 100)
    assert np.array_equal(idx, fixed_subset(y))

def test_damaged_cifar10_keys_and_labels():
    sets = damaged_cifar10(x_fake_10k, y_fake_10k, seed=0)
    assert len(sets) == 30 and "pixelate/5" in sets
    imgs, labels = sets["contrast/2"]
    assert imgs.shape == (1000, 32, 32, 3)
    assert np.array_equal(labels, y_fake_10k[fixed_subset(y_fake_10k)])
```

- [ ] **Step 2: Run** `uv run pytest tests/test_shift_datasets.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement `DAMAGES`, `damage`, `fixed_subset`, `damaged_cifar10`** in `shift_datasets.py`, with a module docstring citing Hendrycks & Dietterich (2019).
- [ ] **Step 4: Run** `uv run pytest tests/test_shift_datasets.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** both files. Message: `Add damaged CIFAR-10 sets for the distribution-shift example`.

### Task 4: Outside datasets

**Files:**
- Modify: `examples/06-distribution-shift/shift_datasets.py`
- Test: `tests/test_shift_datasets.py`

**Interfaces:**
- Produces:
  - `OUTSIDE = ("svhn", "cifar100", "dtd", "random_noise")`
  - `to_cifar_format(images: Iterable[PIL.Image.Image | np.ndarray]) -> np.ndarray` — centre square crop, RGB, `resize((32, 32), Image.BILINEAR)`, uint8 `(N, 32, 32, 3)`.
  - `outside_datasets(data_dir: Path, seed: int = 0, n: int = 2000, n_noise: int = 1000, download: bool = True) -> dict[str, np.ndarray]` — keys `OUTSIDE`; SVHN/CIFAR-100/DTD subsampled with `np.random.default_rng(0)` (always 0) to `n`; `random_noise` uniform uint8 from `np.random.default_rng(seed)`. torchvision: `SVHN(split="test")`, `CIFAR100(train=False)`, `DTD(split="test")`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_to_cifar_format_handles_shapes():
    imgs = [np.zeros((40, 60, 3), np.uint8), np.zeros((20, 20), np.uint8)]  # wide RGB, grayscale
    out = to_cifar_format(imgs)
    assert out.shape == (2, 32, 32, 3) and out.dtype == np.uint8

```

  Add keyword `only: tuple[str, ...] = OUTSIDE` to `outside_datasets` so tests can build just `random_noise` offline. Then:

```python
def test_random_noise_depends_on_seed(tmp_path):
    a = outside_datasets(tmp_path, seed=1, download=False, only=("random_noise",))["random_noise"]
    b = outside_datasets(tmp_path, seed=1, download=False, only=("random_noise",))["random_noise"]
    c = outside_datasets(tmp_path, seed=2, download=False, only=("random_noise",))["random_noise"]
    assert a.shape == (1000, 32, 32, 3) and np.array_equal(a, b) and not np.array_equal(a, c)

DATA = Path(__file__).resolve().parents[1] / "examples/06-distribution-shift/data"

@pytest.mark.skipif(not DATA.exists(), reason="outside datasets not downloaded")
def test_outside_datasets_format():
    sets = outside_datasets(DATA, download=False)
    assert set(sets) == set(OUTSIDE)
    for name in ("svhn", "cifar100", "dtd"):
        assert sets[name].shape == (2000, 32, 32, 3) and sets[name].dtype == np.uint8
```

- [ ] **Step 2: Run** `uv run pytest tests/test_shift_datasets.py -v`. Expected: new tests FAIL.
- [ ] **Step 3: Implement `OUTSIDE`, `to_cifar_format`, `outside_datasets`.**
- [ ] **Step 4: Download once and run.** `uv run python -c "import sys; sys.path.insert(0,'examples/06-distribution-shift'); from shift_datasets import *; from pathlib import Path; print({k: v.shape for k, v in outside_datasets(Path('examples/06-distribution-shift/data')).items()})"` prints four `(…, 32, 32, 3)` shapes; then `uv run pytest tests/test_shift_datasets.py -v` — all PASS, none skipped.
- [ ] **Step 5: Commit** both files. Message: `Add outside-dataset sets (SVHN, CIFAR-100, DTD, noise) for distribution shift`.

### Task 5: Per-group scoring and result storage

**Files:**
- Create: `experiments/shift.py` (scoring + storage + markdown part)
- Test: `tests/test_shift_experiment.py`

**Interfaces:**
- Consumes: `safetycage.utils.metrics.calculate_confusion_rates`, `precision`, `recall`, `specificity`, `MCC`.
- Produces:
  - `score_group(incorrect: np.ndarray, flagged: np.ndarray, scores: np.ndarray, leq: bool) -> dict` — keys `n, accuracy, flagged_share, TP, FP, FN, TN, recall, specificity, precision, MCC, AUROC`. `accuracy = 1 - incorrect.mean()`. When `incorrect` is all 1 or all 0, every metric that needs both classes is `None` (specificity/precision/MCC/AUROC when all wrong; recall/precision/MCC/AUROC when all right). AUROC via `sklearn.metrics.roc_auc_score(incorrect, -scores if leq else scores)` (pass the cage's `leq`). Floats as Python `float`, counts as `int`.
  - `RESULTS_PATH = experiments/shift_results.json`, `COMPARE_PATH = experiments/shift_compare.md`
  - `upsert_records(path: Path, records: list[dict]) -> None` — key `(pipeline, method, seed, group)`; replaces matching records, appends new ones, keeps file order stable.
  - `write_compare(records: list[dict], path: Path) -> None` — per pipeline: one table per metric in `("recall", "specificity", "MCC", "accuracy")`, rows = groups (clean first, damaged in `DAMAGES` order, outside in `OUTSIDE` order), columns = methods, cells `mean ± std` over seeds (`"n/a"` when all `None`).

- [ ] **Step 1: Write the failing tests:**

```python
scores = np.array([0.1, 0.9, 0.2, 0.8, 0.7])  # low = suspicious (leq=True)

def test_score_group_counts():
    incorrect = np.array([1, 1, 0, 0, 0])
    flagged   = np.array([1, 0, 1, 0, 0], bool)
    r = score_group(incorrect, flagged, scores, leq=True)
    assert (r["TP"], r["FN"], r["FP"], r["TN"]) == (1, 1, 1, 2)
    assert r["recall"] == 0.5 and r["specificity"] == pytest.approx(2/3)
    assert r["accuracy"] == 0.6 and r["flagged_share"] == 0.4

def test_score_group_all_wrong():
    r = score_group(np.ones(4, int), np.array([1, 1, 0, 0], bool), scores[:4], leq=True)
    assert r["recall"] == 0.5 and r["TN"] == 0 and r["FP"] == 0
    assert r["specificity"] is None and r["precision"] is None and r["MCC"] is None and r["AUROC"] is None

def test_upsert_replaces_same_key(tmp_path):
    p = tmp_path / "r.json"
    rec = dict(pipeline="cifar10", method="MSP", seed=0, group="clean", recall=0.1)
    upsert_records(p, [rec]); upsert_records(p, [{**rec, "recall": 0.2}])
    rows = json.loads(p.read_text())
    assert len(rows) == 1 and rows[0]["recall"] == 0.2

def test_write_compare_mean_std(tmp_path):
    recs = [dict(pipeline="cifar10", method="MSP", seed=s, group="clean",
                 recall=v, specificity=None, MCC=0.5, accuracy=0.7) for s, v in [(0, 0.4), (1, 0.6)]]
    write_compare(recs, tmp_path / "c.md")
    text = (tmp_path / "c.md").read_text()
    assert "0.500 ± 0.141" in text and "n/a" in text
```

- [ ] **Step 2: Run** `uv run pytest tests/test_shift_experiment.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement `score_group`, `upsert_records`, `write_compare`** (std = sample std, `ddof=1`, 0 for one seed).
- [ ] **Step 4: Run** `uv run pytest tests/test_shift_experiment.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** both files. Message: `Add per-group scoring and result storage for the shift experiment`.

### Task 6: ConvNeXt backbone, head, feature cache and ModelModule

**Files:**
- Create: `examples/06-distribution-shift/convnext.py`, `examples/06-distribution-shift/convnext_modelmodule.py`
- Test: `tests/test_convnext_modelmodule.py` (`pytest.importorskip("timm")`)

**Interfaces:**
- Produces (`convnext.py`):
  - `WEIGHTS_PATH: Path`, `WEIGHTS_URL: str`, `RESOLUTION = 160`
  - `load_backbone(weights_path: Path = WEIGHTS_PATH) -> nn.Module` — `timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=0, pretrained_cfg_overlay=dict(file=str(weights_path)))`, eval mode. Missing file → `FileNotFoundError` with path and `WEIGHTS_URL`.
  - `class MLPHead(nn.Module)` — `fc1: Linear(768, 128)`, `fc2: Linear(128, 10)`, `forward = fc2(relu(fc1(x)))`.
  - `train_head(features: np.ndarray, y: np.ndarray, seed: int = 42, epochs: int = 40) -> MLPHead` — AdamW lr 1e-3, weight decay 1e-2, batch 256, `torch.manual_seed(seed)`; returns eval-mode head.
  - `class FeatureCache` — `__init__(backbone: nn.Module, cache_dir: Path, device: str = "cpu", batch_size: int = 64)`; `__call__(images: np.ndarray) -> np.ndarray` takes float `(N, 3, 32, 32)` in [0, 1], returns float32 `(N, 768)`. Keys: `hashlib.sha1(image.tobytes()).hexdigest()` per image (after `np.ascontiguousarray(..., dtype=np.float32)`). Storage: chunk files `cache_dir/<sha1 of joined new keys>.npz` with arrays `keys` and `features`; all chunks loaded into an in-memory dict at init. Misses: bilinear upscale to `RESOLUTION`, normalise with `backbone.pretrained_cfg["mean"/"std"]`, forward in `torch.no_grad()`, written as one new chunk per call. Prints progress every 20 batches.
- Produces (`convnext_modelmodule.py`):
  - `class ConvNeXtModelModule(ModelModule)` — `__init__(selected_layers: str | list[str] = "hidden", use_onehot_encoder: bool = False, model: MLPHead = ..., features: FeatureCache = ..., **kwargs)`; `AVAILABLE_LAYERS = ("features", "hidden")`, invalid layer → `ValueError`; `last_layer = "logits"`. `_get_probabilities(x) -> (N, 10)` softmax; `_get_predictions(x) -> (N,)` int64 (one-hot when `use_onehot_encoder`); `_get_activations(x)` → `{"features": f, "hidden": relu(fc1(f))}` filtered to `selected_layers`; `_get_pre_activations(x)` → same with pre-ReLU `fc1(f)`. All float64 numpy.

- [ ] **Step 1: Write the failing tests** with a fake backbone (no weights needed):

```python
class FakeBackbone(nn.Module):  # (N,3,160,160) -> (N,768); counts calls
    pretrained_cfg = {"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)}
    def __init__(self): super().__init__(); self.lin = nn.Linear(3, 768); self.calls = 0
    def forward(self, x): self.calls += len(x); return self.lin(x.mean((2, 3)))

def test_cache_hits_for_subset_and_new_instance(tmp_path):
    bb = FakeBackbone(); x = np.random.default_rng(0).random((10, 3, 32, 32), dtype=np.float32)
    f = FeatureCache(bb, tmp_path)(x)
    assert f.shape == (10, 768) and bb.calls == 10
    FeatureCache(bb, tmp_path)(x[[2, 5]]); assert bb.calls == 10
    np.testing.assert_allclose(FeatureCache(bb, tmp_path)(x[[2, 5]]), f[[2, 5]])

def test_modelmodule_layers(tmp_path):
    mm = ConvNeXtModelModule(["features", "hidden"], model=MLPHead(), features=FeatureCache(FakeBackbone(), tmp_path))
    acts, pre = mm._get_activations(x), mm._get_pre_activations(x)
    assert acts["features"].shape == (10, 768) and acts["hidden"].shape == (10, 128)
    assert (acts["hidden"] >= 0).all() and (pre["hidden"] < 0).any()
    assert mm._get_probabilities(x).sum(1) == pytest.approx(np.ones(10))
    with pytest.raises(ValueError): ConvNeXtModelModule("fc9", model=MLPHead(), features=...)

def test_load_backbone_missing_weights_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="huggingface.co/timm/convnext_tiny"):
        load_backbone(tmp_path / "nope.safetensors")

def test_train_head_is_deterministic():
    f = np.random.default_rng(0).normal(size=(300, 768)).astype(np.float32); y = np.arange(300) % 10
    a, b = train_head(f, y, epochs=2), train_head(f, y, epochs=2)
    assert torch.equal(a.fc1.weight, b.fc1.weight)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_convnext_modelmodule.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement `convnext.py` and `convnext_modelmodule.py`.**
- [ ] **Step 4: Run** `uv run pytest tests/test_convnext_modelmodule.py -v`. Expected: PASS. Also `uv run python -c "...load_backbone()..."` with the real weights loads without error.
- [ ] **Step 5: Commit** the three files. Message: `Add ConvNeXt backbone, head, feature cache and model module`.

### Task 7: ConvNeXt pipeline in the registry, excluded from `all`

**Files:**
- Modify: `experiments/registry.py`, `experiments/run.py` (one hunk: the `all` expansion)
- Test: `tests/test_experiments_registry.py`

**Interfaces:**
- Consumes: Task 6 names; `CIFAR10DataModule` from `examples/03-cifar10-cnn`.
- Produces:
  - `_cifar10_raw(train: bool) -> tuple[np.ndarray, np.ndarray]` — uint8 `(N, 32, 32, 3)`, int64 labels, via `torchvision.datasets.CIFAR10(root=EXAMPLES_DIR / "03-cifar10-cnn" / "data", train=train, download=True)`.
  - `_convnext_pipeline(device="cpu", layers=("hidden",)) -> (ConvNeXtModelModule, CIFAR10DataModule)` — splits by index on the training set: head 0–19 999, `data_train` 20 000–29 999, `data_val` 30 000–34 999; `data_test` = test split; `CIFAR10DataModule(normalize=False, ...)`. Head loaded from `examples/06-distribution-shift/convnext_head.pt` or trained with `train_head` on cached features of images 0–19 999 and saved. Feature cache dir `examples/06-distribution-shift/features/`.
  - `PIPELINES["convnext"] = _convnext_pipeline`; `DEFAULT_PIPELINES = ("mnist", "cifar10")` — what `all` means.
  - `run.py`: `pipelines = list(DEFAULT_PIPELINES) if args.pipeline == ["all"] else args.pipeline` (import `DEFAULT_PIPELINES`).

- [ ] **Step 1: Write the failing tests:**

```python
def test_convnext_registered_but_not_in_all():
    from experiments.registry import PIPELINES, DEFAULT_PIPELINES
    assert "convnext" in PIPELINES and "convnext" not in DEFAULT_PIPELINES
    assert set(DEFAULT_PIPELINES) == {"mnist", "cifar10"}

WEIGHTS = EXAMPLES_DIR / "06-distribution-shift/weights/convnext_tiny.fb_in22k_ft_in1k.safetensors"

@pytest.mark.skipif(not WEIGHTS.exists(), reason="ConvNeXt weights not present")
def test_convnext_pipeline_splits():
    pytest.importorskip("timm")
    mm, dm = PIPELINES["convnext"]()
    assert [len(dm.data_train[1]), len(dm.data_val[1]), len(dm.data_test[1])] == [10000, 5000, 10000]
    assert dm.data_test[0].min() >= 0 and dm.data_test[0].max() <= 1   # not normalized
    assert mm.selected_layers == ["hidden"]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_experiments_registry.py -v`. Expected: the two new tests FAIL.
- [ ] **Step 3: Implement** the registry additions and the `run.py` change.
- [ ] **Step 4: Run** `uv run pytest tests/test_experiments_registry.py -v`. Expected: PASS (`test_convnext_pipeline_splits` runs the ~20-minute first feature pass for 35 000 training images; that is expected once). Note the printed head test accuracy for the README.
- [ ] **Step 5: Commit** `experiments/registry.py`, `tests/test_experiments_registry.py`, and only the `all` hunk of `experiments/run.py`. Message: `Register the ConvNeXt pipeline, kept out of 'all'`.

### Task 8: Shift experiment runner and CLI; CNN results

**Files:**
- Modify: `experiments/shift.py`
- Create (generated): `experiments/shift_results.json`, `experiments/shift_compare.md`
- Test: `tests/test_shift_experiment.py`

**Interfaces:**
- Consumes: Tasks 3–5, 7; `PIPELINES`, `DEFAULT_PIPELINES`, `SAFETYCAGES`, `_cifar10_raw`.
- Produces:
  - `shift_groups(seed: int) -> dict[str, tuple[np.ndarray, np.ndarray | None]]` — `"clean"` (CIFAR-10 test split), 30 damaged keys, 4 outside keys (labels `None`).
  - `run_shift_experiment(pipeline: str, safetycage: str, seed: int, device="cpu", cage_kwargs=None, pipeline_kwargs=None, groups=None) -> list[dict]` — sets `np.random.seed(seed)` and `torch.manual_seed(seed)`; builds pipeline; constructs cage with registry defaults + overrides; `cage.fit(find_threshold=True, metric_fn=MCC)`; for each group: `x, y = data_module._transform(raw, labels or zeros)`, `y_pred = model_module._get_predictions(x)`, `scores = cage.predict(x, y_pred)`, `incorrect = ones if labels is None else (y_pred != labels)`, `flagged = cage.flag(scores)`; record = `{"pipeline", "method": type(cage).__name__, "layers": model_module.selected_layers, "seed", "group", "threshold", **score_group(incorrect, flagged, scores, cage.leq)}`. `groups` lets tests pass small arrays.
  - CLI `python -m experiments.shift --pipeline ... --safetycage ... --seeds 0 1 2 [--device] [--cage-kwargs JSON] [--pipeline-kwargs JSON]`; `all` expands to `DEFAULT_PIPELINES` / `SAFETYCAGES`; each (pipeline, method, seed) in `try`, failures logged with traceback to `experiments/logs/` and skipped; after the loop `upsert_records` then `write_compare` over the whole results file. Groups are built once per seed with `shift_groups(seed)` and passed to every combination.

- [ ] **Step 1: Write the failing tests** (fast; no real data):

Stub pipeline for both tests: two Gaussian blobs in 2-D (300 points per class, 3 classes), a fitted `LogisticRegression` wrapped in `SklearnModelModule`, and an `ArrayDataModule` subclass whose `_transform(x, y)` returns `(np.asarray(x, np.float32), np.asarray(y))`. Register it with `monkeypatch.setitem(registry.PIPELINES, "stub", factory)`, and monkeypatch `shift.RESULTS_PATH`, `shift.COMPARE_PATH` and `shift.LOGS_DIR` to `tmp_path`. `main` takes `argv: list[str] | None = None`; for the stub, monkeypatch `shift.shift_groups` to return the small groups.

```python
def test_run_shift_experiment_on_stub(monkeypatch):
    # groups={"clean": (x, y), "svhn": (x2, None)}
    recs = run_shift_experiment("stub", "msp", seed=0, groups=groups)
    assert {r["group"] for r in recs} == {"clean", "svhn"}
    svhn = next(r for r in recs if r["group"] == "svhn")
    assert svhn["TN"] == 0 and svhn["specificity"] is None

def test_failing_cage_is_skipped(monkeypatch, tmp_path):
    # monkeypatch.setitem(registry.SAFETYCAGES, "boom", (BoomCage, {})); BoomCage.fit raises RuntimeError
    main(["--pipeline", "stub", "--safetycage", "boom", "msp", "--seeds", "0"])
    rows = json.loads((tmp_path / "shift_results.json").read_text())
    assert rows and {r["method"] for r in rows} == {"MSP"}
```

- [ ] **Step 2: Run** `uv run pytest tests/test_shift_experiment.py -v`. Expected: new tests FAIL.
- [ ] **Step 3: Implement `shift_groups`, `run_shift_experiment`, `main`.**
- [ ] **Step 4: Run tests**, then the real CNN sweep: `uv run python -m experiments.shift --pipeline cifar10 --safetycage all --seeds 0 1 2`. Expected: log ends with `N of N combinations succeeded` (RED takes minutes per seed); `shift_compare.md` has a `cifar10` section with all 35 groups.
- [ ] **Step 5: Commit** `experiments/shift.py`, `tests/test_shift_experiment.py`, `experiments/shift_results.json`, `experiments/shift_compare.md`. Message: `Add the distribution-shift experiment and CIFAR-10 CNN results`.

### Task 9: ConvNeXt results

**Files:**
- Modify (generated): `experiments/shift_results.json`, `experiments/shift_compare.md`

- [ ] **Step 1: Run** `uv run python -m experiments.shift --pipeline convnext --safetycage msp doctor mahalanobis spardacus linear_probe random_baseline --seeds 0 1 2` (run in the background; first run extracts features for ~37 000 shifted images). Expected: all combinations succeed, or failures are logged with a reason (e.g. Mahalanobis covariance), which goes into the README in Task 11. RED is left out by default because it fits a Gaussian process on 3×32×32 inputs at 10 000 samples; note this in the README.
- [ ] **Step 2: Check** `shift_compare.md` has a `convnext` section and the clean-group accuracy matches the head accuracy noted in Task 7.
- [ ] **Step 3: Commit** the two result files. Message: `Add ConvNeXt distribution-shift results`.

### Task 10: Tutorial notebook (CIFAR-10 CNN)

**Files:**
- Create: `examples/06-distribution-shift/tutorial.ipynb`

**Interfaces:**
- Consumes: `shift_datasets` (Tasks 3–4); `CIFAR10DataModule`, `CNNModelModule`, `CNN` from `examples/03-cifar10-cnn` (via `sys.path.insert(0, "../03-cifar10-cnn")`); `experiments.registry._cifar10_split` is **not** used — the notebook repeats example 03's split cells so it stands alone; `experiments.shift.score_group`.

Follow `examples/01-mnist/tutorial.ipynb` cell for cell where it applies, with its short markdown. Sections and contents are fixed by the spec's "Notebook (CIFAR-10 CNN)" outline (items 1–8). One seed (0). Methods: MSP, DOCTOR (`method="max"`), Mahalanobis, SPARDACUS, LinearProbe with the registry's default kwargs; each `fit()` then `fit_threshold(metric_fn=MCC)` on `data_module.data_val`.

- [ ] **Step 1: Write the notebook** (markdown cells ≤ 6 lines each, like the template).
- [ ] **Step 2: Execute** `uv run --group examples jupyter nbconvert --to notebook --execute --inplace examples/06-distribution-shift/tutorial.ipynb` from `examples/06-distribution-shift/`. Expected: exits 0; outputs saved.
- [ ] **Step 3: Check** the notebook's clean-group recall/specificity per method are within the seed-0 values in `experiments/shift_results.json` for `cifar10` (same model, same splits, same seed → equal up to rounding).
- [ ] **Step 4: Commit** the notebook. Message: `Add distribution-shift tutorial notebook on the CIFAR-10 CNN`.

### Task 11: Documentation and final verification

**Files:**
- Modify: `experiments/README.md` (new "Distribution shift" section), `CHANGELOG.md` (Unreleased bullet; stage only that hunk), `README.md` (Tutorials line mentions example 06)

- [ ] **Step 1: Write the `experiments/README.md` section:** what the groups are (table of damages and parameters, outside sets), the scoring rule (ground truth = prediction wrong; outside always wrong; threshold on clean validation with MCC), how to run (`--pipeline cifar10`, `--pipeline convnext` explicitly, weights path and URL, first-run time), RED left out for ConvNeXt, and any failed combinations from Task 9 with reasons.
- [ ] **Step 2: Add the CHANGELOG bullet** under `## Unreleased` / `### Feature`: distribution-shift experiment and example 06 (examples/experiments only; no library change).
- [ ] **Step 3: Verify.** `uv run pytest -q` → all pass (skips only for missing optional downloads). `uv run --group docs sphinx-build -q -E -W -b html docs /tmp/docs_html` → exit 0. `git status --short` shows no weights, features, data or `.pt` files staged or untracked-but-unignored under `examples/06-distribution-shift/`.
- [ ] **Step 4: Commit** the three docs files (CHANGELOG hunk only). Message: `Document the distribution-shift experiment and example`.
