<p align="center">
  <img src="docs/_static/logo-2.png" height="300" alt="Project Logo">
</p>

<p align="center">
  <a href="https://pypi.org/project/safetycage/"><img src="https://img.shields.io/pypi/v/safetycage.svg?cacheSeconds=3600" alt="PyPI version"></a>
  <a href="https://safetycage.readthedocs.io/"><img src="https://img.shields.io/readthedocs/safetycage" alt="Docs"></a>
  <a href="https://pypi.org/project/safetycage/"><img src="https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FSINTEF%2Fsafetycage%2Fmain%2Fpyproject.toml&cacheSeconds=3600" alt="Python versions"></a>
  <a href="https://github.com/SINTEF/safetycage/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/safetycage.svg?cacheSeconds=3600" alt="License"></a>
</p>

SafetyCage is a Python package for **detecting misclassified predictions** from machine learning models in classification tasks. It provides a unified interface for multiple statistical detection methods, enabling users to quantify prediction reliability and flag potentially incorrect outputs across different models and datasets easily.

Available on PyPI: https://pypi.org/project/safetycage/.

Full documentation is available at https://safetycage.readthedocs.io/.

## Background

The idea behind safetycage is that we can find statistics on each predicted sample and compare that statistic to some statistic threshold to predict whether the sample prediction was incorrectly classified.

## Description
Machine learning models can produce incorrect predictions with high confidence. SafetyCage addresses this by providing post-hoc misclassification detection methods that operate on model outputs or internal representations.

The package includes several methods:

- MSP (Maximum Softmax Probability)
- DOCTOR (Error probability estimation)
- Mahalanobis (Distance-based statistical testing)
- SPARDACUS (Projection + density estimation approach)
- RED (Residual-based Error Detection: a Gaussian process that corrects the model's confidence using its inputs and output probabilities)
- LinearProbe (Logistic regression on hidden-layer activations that predicts whether a prediction is wrong)
- RandomBaseline (Random flagging weighted by each class's error rate; a reference point other methods should beat)
- SpardacusRegressor (*experimental*: a SPARDACUS-style detector for regression models)

Each method outputs a statistic or p-value that reflects how likely a prediction is to be incorrect.

Alternatively, you can implement your own method by initializing a base class from the safetycage abstract base class, which defines how methods should be implemented.

## Requirements
safetycage requires Python **3.13** or later.

Core dependencies (installed automatically): `joblib`, `matplotlib`, `numpy`.

## Installation

```bash
pip install safetycage
# or: uv add safetycage
```

Some methods need extra dependencies, installed via `pip install safetycage[extra]` (or `uv add "safetycage[extra]"`):

| Extra | Uses | Adds |
| --- | --- | --- |
| `red` | `RED` | `torch`, `gpytorch` |
| `spardacus` | `SPARDACUS`, `SpardacusRegressor` | `statsmodels`, `scipy`, `scikit-learn`, `tqdm` |
| `mahalanobis` | `Mahalanobis` | `statsmodels`, `scipy` |
| `linearprobe` | `LinearProbe` | `scikit-learn` |
| `torch` | `TorchModelModule` | `torch` |


<!-- ## Visuals
- could put a gif on installing and using the package - don't think this is very necessary, should be obvious -->

## Tutorials & Examples

To learn how to use safetycage, check out the [`examples/`](https://github.com/SINTEF/safetycage/tree/main/examples) directory in this repository. It contains complete integrations with runnable notebooks, including scripts to train models to test the safetycage methods on. `examples/06-distribution-shift/` shows how the methods behave when images are damaged or come from other datasets.

## Changelog
See the [CHANGELOG.MD](https://github.com/SINTEF/safetycage/blob/main/CHANGELOG.md) for details on versioning.

## Support
If you encounter issues or have questions:
- Open an issue on the repository: https://github.com/SINTEF/safetycage/issues.

<!-- ## Roadmap
- TBD -->

## Contributing
Contributions are welcome. See [CONTRIBUTING.md](https://github.com/SINTEF/safetycage/blob/main/CONTRIBUTING.md) for how to report issues, set up a development environment and open a pull request.

## Authors
*   **Pål Vegard Bun Johnsen** ([palVJ](https://github.com/palVJ))
*   **Joel Bjervig** ([joelbjervig](https://github.com/joelbjervig))
*   **Julia Qiu** ([jq11](https://github.com/jq-11))

## Acknowledgment

The MSP method was introduced by Hendrycks and Gimpel in [*A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*](https://arxiv.org/pdf/1610.02136).

The DOCTOR method was introduced by Granese et al. in [*DOCTOR: A Simple Method for Detecting Misclassification Errors*](https://arxiv.org/abs/2106.02395).

The Mahalanobis method is described in [Johnsen et al.](https://proceedings.mlr.press/v233/johnsen24a.html).

The SPARDACUS method is described in [Johnsen et al.](https://proceedings.mlr.press/v265/johnsen25a.html).

A proper citation for these methods is provided in the docstring of the code using these methods.

A special thank you goes to previous co-authors of the methods we have built, Filippo Remonato, Shawn Benedict, and Albert Ndur-Osei.

<!-- unsure how to cite these people -->

## License
This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Project status
Active and under development!

## Citation
If you use safetycage, please cite us!

<!-- Include bibtex/apa citation -->