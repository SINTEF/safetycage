# Contributing to safetycage

Thanks for your interest. Bug reports, questions, ideas and code are all welcome.

## Questions and bug reports

Open an issue at <https://github.com/SINTEF/safetycage/issues>. For a bug, include:

- what you ran (a short code snippet if possible),
- what you expected and what happened (the full error message),
- your safetycage, Python and operating-system versions.

## Proposing a change

1. Open an issue first for anything beyond a small fix, so we can agree on the approach.
2. Fork the repository and create a branch from `main`.
3. Make the change, with tests (see below).
4. Add a line under `## Unreleased` in `CHANGELOG.md`.
5. Open a pull request against `main` and link the issue. A maintainer reviews it before merging.

## Development setup

We use [uv](https://docs.astral.sh/uv/). Python 3.13 or later is required.

```bash
git clone https://github.com/SINTEF/safetycage.git
cd safetycage
uv sync --all-extras                 # package, optional extras and the test tools
uv run pytest                        # run the tests
uv run --group docs sphinx-build -W -b html docs docs/_build/html   # build the docs
```

`uv sync --all-extras --group examples` also installs what the example notebooks need.

## Guidelines

- **Tests:** new behaviour and bug fixes come with a test under `tests/`.
  A bug fix should include a test that fails without the fix.
- **Style:** match the surrounding code. Public classes and functions get
  Google-style docstrings; the API docs are built from them.
- **New methods:** subclass `safetycage.safetycage.SafetyCage`. See
  `src/safetycage/methods/` for examples.
- **AI tools:** if you used AI assistance for a substantial part of a
  contribution, say so in the pull request. You are responsible for
  reviewing and understanding everything you submit.

## Releases

Maintainers release to PyPI following [`RELEASING.md`](RELEASING.md).

## Governance

safetycage is maintained by its authors at SINTEF (see the README). Maintainers
review and merge pull requests and decide on releases. Issues are answered on
a best-effort basis.
