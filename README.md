# spec-steer

Privacy-preserving personalized LLM generation via speculative decoding.

## What it does

LLM personalization typically requires sending private user data to the cloud or settling for weak on-device models. spec-steer implements the SpecSteer Draft-Verify-Recover pipeline — an asymmetric edge-cloud framework where the edge model drafts tokens using private context, the cloud verifies via ratio-based acceptance without seeing raw data, and rejected tokens get local steering recovery. This achieves speculative-decoding speedups while keeping private data on-device.

## Install

```bash
pip install spec-steer
```

Or from source:

```bash
git clone https://github.com/timholm/spec-steer.git
cd spec-steer
pip install .
```

## Usage

### Basic generation with private context

```python
from spec_steer import EdgeModel, NGramModel, PipelineConfig, generate

# Set up cloud and base models
cloud = NGramModel(vocab_size=32, smoothing=0.01)
cloud.train([[0, 1, 2, 3, 4, 5] * 10])

base = NGramModel(vocab_size=32, smoothing=0.01)
base.train([[0, 1, 2, 3, 4, 5] * 10])

# Create edge model with private user bias (e.g., user prefers tokens 5 and 12)
edge = EdgeModel(base, private_bias={5: 0.8, 12: 0.2}, bias_strength=0.3)

# Run the Draft-Verify-Recover pipeline
result = generate(
    edge_model=edge,
    cloud_model=cloud,
    prefix=[0],
    config=PipelineConfig(draft_length=5, max_tokens=50, seed=42),
)

print(f"Generated {len(result.tokens)} tokens")
print(f"Acceptance rate: {result.acceptance_rate:.1%}")
print(f"Speedup estimate: {result.speedup_estimate:.2f}x")
```

### Measuring privacy leakage

```python
from spec_steer import EdgeModel, NGramModel, compute_privacy_leakage, normalize

base = NGramModel(vocab_size=8, smoothing=1.0)
edge = EdgeModel(base, private_bias={3: 1.0}, bias_strength=0.5)

base_dist = base.next_token_probs([0])
edge_dist = edge.next_token_probs([0])

leakage = compute_privacy_leakage(edge_dist, base_dist)
print(f"KL divergence (privacy leakage): {leakage:.4f}")
```

### Using stop tokens

```python
result = generate(
    edge_model=edge,
    cloud_model=cloud,
    prefix=[0],
    config=PipelineConfig(draft_length=5, max_tokens=100, seed=42),
    stop_token=3,  # Stop when token 3 is generated
)
```

## API

### Core pipeline

- **`generate(edge_model, cloud_model, prefix, config?, stop_token?) -> GenerationResult`** — Run the full Draft-Verify-Recover pipeline. Returns generated tokens with acceptance/speedup statistics.
- **`draft(edge_model, prefix, num_tokens, rng?) -> DraftResult`** — Draft speculative tokens from the edge model using private context.
- **`verify(cloud_model, prefix, draft_result, rng?) -> VerifyResult`** — Verify drafted tokens via ratio-based acceptance (`min(1, p(t)/q(t))`).
- **`recover(edge_model, prefix, accepted_tokens, cloud_dist, edge_dist, rng?) -> TokenId | None`** — Sample from the residual distribution `max(0, p(t) - q(t))` on rejection. Returns `None` if all tokens were accepted.

### Models

- **`NGramModel(vocab_size=32, smoothing=0.01)`** — Simple bigram/unigram model for testing. Call `.train(sequences)` with lists of token ID sequences.
- **`EdgeModel(base_model, private_bias?, bias_strength=0.3)`** — Wraps a base model and blends in private user context. Call `.set_private_context(bias)` to update.
- **`LanguageModel`** — Protocol requiring `next_token_probs(token_ids) -> Distribution` and `vocab_size: int`.

### Data classes

- **`PipelineConfig(draft_length=5, max_tokens=50, seed=None)`** — Pipeline configuration.
- **`GenerationResult`** — Has `.tokens`, `.acceptance_rate`, `.speedup_estimate`, `.total_drafted`, `.total_accepted`, `.total_recovered`, `.iterations`.
- **`DraftResult`** — Has `.tokens` and `.edge_distributions`.
- **`VerifyResult`** — Has `.accepted_tokens`, `.num_accepted`, `.cloud_distributions`, `.first_rejected_cloud_dist`.

### Utilities

- **`normalize(dist) -> Distribution`** — Normalize a token probability distribution to sum to 1.
- **`sample_from(dist, rng?) -> TokenId`** — Sample a token from a categorical distribution.
- **`sanitize_for_cloud(draft_result) -> (tokens, distributions)`** — Extract only the data sent to the cloud (token IDs and edge distributions, no private context).
- **`compute_privacy_leakage(edge_dist, base_dist) -> float`** — KL divergence measuring information leakage from private context.

### Type aliases

- `TokenId = int`, `Prob = float`, `Distribution = dict[TokenId, Prob]`

## Architecture

The project is a single-module Python library:

- **`spec_steer.py`** — All implementation: distribution utilities (`normalize`, `sample_from`), the `LanguageModel` protocol, `NGramModel` (bigram/unigram for testing), `EdgeModel` (private context blending), and the three pipeline stages (`draft`, `verify`, `recover`) composed by `generate`. Also includes privacy utilities (`sanitize_for_cloud`, `compute_privacy_leakage`).
- **`test_spec_steer.py`** — Comprehensive pytest test suite covering every component: distribution math, model behavior, each pipeline stage in isolation, end-to-end generation, and privacy utilities.
- **`SPEC.md`** — Original requirements and design rationale.
- **`Makefile`** — Build/test commands (`make test`, `make lint`).
- **`pyproject.toml`** — Package metadata (Python >=3.11, setuptools).

## License

MIT
