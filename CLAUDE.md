# spec-steer

## Build & Test

- Test: `make test` (runs `python3 -m pytest`)
- Lint: `make lint` (runs `python3 -m ruff check .`)
- Language: Python >=3.11

## Architecture

Single-module library in `spec_steer.py`. All code lives in one file, organized into sections:

1. **Distribution utilities** — `normalize()`, `sample_from()` for token probability distributions (`dict[TokenId, Prob]`)
2. **Model interfaces** — `LanguageModel` protocol (requires `next_token_probs` and `vocab_size`), `NGramModel` (bigram/unigram with Laplace smoothing), `EdgeModel` (wraps base model + private bias blending)
3. **Pipeline stages** — `draft()` generates speculative tokens on edge, `verify()` does ratio-based acceptance on cloud (`min(1, p/q)`), `recover()` samples from residual distribution (`max(0, p-q)`) on rejection
4. **Full pipeline** — `generate()` orchestrates Draft-Verify-Recover loop with `PipelineConfig` and returns `GenerationResult`
5. **Privacy utilities** — `sanitize_for_cloud()` extracts only transmittable data, `compute_privacy_leakage()` measures KL divergence

Tests are in `test_spec_steer.py` using pytest, organized by component with helper factories (`make_trained_model`, `make_biased_model`).

## Patterns

- **Type aliases** at module top: `TokenId = int`, `Prob = float`, `Distribution = dict[TokenId, Prob]`
- **Protocol-based model interface** — any model implementing `next_token_probs` and `vocab_size` works
- **Dataclasses** for all structured data (`DraftResult`, `VerifyResult`, `PipelineConfig`, `GenerationResult`)
- **Optional RNG injection** — all stochastic functions accept `rng: random.Random | None` for deterministic testing
- **Tests use class grouping** — one `Test*` class per component, helper factories at top of test file

## Common Tasks

- **Add a new pipeline stage**: Add a dataclass for the result, implement the stage function following the pattern of `draft`/`verify`/`recover`, integrate into `generate()`
- **Support a new model type**: Implement the `LanguageModel` protocol (`next_token_probs` and `vocab_size`)
- **Add privacy metrics**: Add functions in the privacy utilities section alongside `compute_privacy_leakage`
- **Fix a bug**: Reproduce with a deterministic seed in a test, then fix. All stochastic functions accept `rng` for reproducibility
- **Run tests**: `make test`
