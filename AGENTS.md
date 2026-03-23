# spec-steer

## Overview

spec-steer is a Python library implementing the SpecSteer Draft-Verify-Recover pipeline for privacy-preserving personalized LLM generation. An edge model drafts tokens using private user context, a cloud model verifies them via ratio-based speculative decoding acceptance (without seeing raw data), and rejected tokens are recovered locally from the residual distribution. Based on the paper at https://arxiv.org/abs/2603.16219.

## Quick Start

```bash
pip install .
make test
```

## Key Files

- **`spec_steer.py`** — Entire implementation: distribution utilities (`normalize`, `sample_from`), `LanguageModel` protocol, `NGramModel` (bigram/unigram for testing), `EdgeModel` (private context blending), pipeline stages (`draft`, `verify`, `recover`), full pipeline (`generate`), and privacy utilities (`sanitize_for_cloud`, `compute_privacy_leakage`).
- **`test_spec_steer.py`** — Pytest test suite with tests for every public function and class, organized into `Test*` classes per component.
- **`SPEC.md`** — Original problem statement, solution design, and expected file list.
- **`Makefile`** — `make test` (pytest), `make lint` (ruff).
- **`pyproject.toml`** — Package config: Python >=3.11, setuptools build.

## How to Extend

- **New model type**: Implement the `LanguageModel` protocol — provide `next_token_probs(token_ids: list[TokenId]) -> Distribution` and a `vocab_size: int` property.
- **New pipeline stage**: Follow the pattern of existing stages — create a result dataclass, write a pure function that takes models/config/rng, and wire it into `generate()`.
- **New privacy metric**: Add a function in the privacy utilities section at the bottom of `spec_steer.py`, following the pattern of `compute_privacy_leakage`.
- **New utility**: Add to the distribution utilities section. Use `Distribution = dict[TokenId, Prob]` type alias.

All stochastic functions accept an optional `rng: random.Random | None` parameter for deterministic behavior. Use this pattern when adding new randomized functionality.

## Testing

- **Run all tests**: `make test`
- **Run a specific test class**: `python3 -m pytest test_spec_steer.py::TestVerify`
- **Run a specific test**: `python3 -m pytest test_spec_steer.py::TestVerify::test_identical_models_accept_all`
- **Test strategy**: Each component has its own `Test*` class. Tests use deterministic seeds via `random.Random(seed)` for reproducibility. Helper factories `make_trained_model()` and `make_biased_model()` create test fixtures. Tests verify both correctness (e.g., accepted tokens are a prefix of draft tokens) and statistical properties (e.g., biased edge has lower acceptance rate).
- **Adding a test**: Add a method to the relevant `Test*` class, or create a new class for a new component. Use `random.Random(seed)` for determinism.
