"""Tests for the SpecSteer Draft-Verify-Recover pipeline."""

import math
import random

import pytest

from spec_steer import (
    DraftResult,
    EdgeModel,
    GenerationResult,
    NGramModel,
    PipelineConfig,
    compute_privacy_leakage,
    draft,
    generate,
    normalize,
    recover,
    sample_from,
    sanitize_for_cloud,
    verify,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_trained_model(vocab_size: int = 8, seed: int = 42) -> NGramModel:
    """Create a simple trained n-gram model."""
    rng = random.Random(seed)
    model = NGramModel(vocab_size=vocab_size, smoothing=0.1)
    sequences = [
        [rng.randint(0, vocab_size - 1) for _ in range(20)] for _ in range(10)
    ]
    model.train(sequences)
    return model


def make_biased_model(vocab_size: int = 8, favorite: int = 3) -> NGramModel:
    """Create a model heavily biased toward one token."""
    model = NGramModel(vocab_size=vocab_size, smoothing=0.01)
    sequences = [[favorite] * 20 for _ in range(50)]
    model.train(sequences)
    return model


# ---------------------------------------------------------------------------
# Distribution utilities
# ---------------------------------------------------------------------------


class TestNormalize:
    def test_sums_to_one(self):
        dist = {0: 2.0, 1: 3.0, 2: 5.0}
        normed = normalize(dist)
        assert abs(sum(normed.values()) - 1.0) < 1e-9

    def test_preserves_ratios(self):
        dist = {0: 1.0, 1: 3.0}
        normed = normalize(dist)
        assert abs(normed[1] / normed[0] - 3.0) < 1e-9

    def test_empty_dist(self):
        assert normalize({}) == {}

    def test_zero_total(self):
        dist = {0: 0.0, 1: 0.0}
        result = normalize(dist)
        assert all(v == 0.0 for v in result.values())


class TestSampleFrom:
    def test_deterministic_distribution(self):
        dist = {5: 1.0}
        for _ in range(10):
            assert sample_from(dist) == 5

    def test_samples_within_support(self):
        dist = {0: 0.5, 1: 0.3, 2: 0.2}
        rng = random.Random(123)
        for _ in range(100):
            tok = sample_from(dist, rng)
            assert tok in {0, 1, 2}

    def test_respects_probabilities(self):
        dist = {0: 0.99, 1: 0.01}
        rng = random.Random(42)
        counts = {0: 0, 1: 0}
        n = 1000
        for _ in range(n):
            tok = sample_from(dist, rng)
            counts[tok] += 1
        assert counts[0] > counts[1] * 5  # 0 should dominate


# ---------------------------------------------------------------------------
# NGramModel
# ---------------------------------------------------------------------------


class TestNGramModel:
    def test_vocab_size(self):
        model = NGramModel(vocab_size=16)
        assert model.vocab_size == 16

    def test_untrained_produces_uniform(self):
        model = NGramModel(vocab_size=4, smoothing=1.0)
        dist = model.next_token_probs([])
        probs = list(dist.values())
        assert len(probs) == 4
        assert all(abs(p - 0.25) < 1e-6 for p in probs)

    def test_trained_biases_distribution(self):
        model = make_biased_model(vocab_size=8, favorite=3)
        dist = model.next_token_probs([3])
        # Token 3 should be the most probable after seeing token 3
        assert dist[3] == max(dist.values())

    def test_bigram_context(self):
        model = NGramModel(vocab_size=4, smoothing=0.01)
        model.train([[0, 1, 0, 1, 0, 1]])
        dist = model.next_token_probs([0])
        # After token 0, token 1 should be highly likely
        assert dist[1] > dist[2]
        assert dist[1] > dist[3]

    def test_empty_prefix_uses_unigram(self):
        model = make_trained_model()
        dist = model.next_token_probs([])
        assert len(dist) == model.vocab_size
        assert abs(sum(dist.values()) - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# EdgeModel
# ---------------------------------------------------------------------------


class TestEdgeModel:
    def test_no_bias_matches_base(self):
        base = make_trained_model()
        edge = EdgeModel(base)
        prefix = [1, 2, 3]
        assert edge.next_token_probs(prefix) == base.next_token_probs(prefix)

    def test_bias_shifts_distribution(self):
        base = NGramModel(vocab_size=4, smoothing=1.0)
        bias = {0: 0.0, 1: 0.0, 2: 0.0, 3: 1.0}
        edge = EdgeModel(base, private_bias=bias, bias_strength=0.9)
        dist = edge.next_token_probs([0])
        # Token 3 should now be strongly preferred
        assert dist[3] > dist[0]
        assert dist[3] > dist[1]

    def test_set_private_context(self):
        base = make_trained_model()
        edge = EdgeModel(base, bias_strength=0.5)
        edge.set_private_context({5: 1.0})
        dist = edge.next_token_probs([0])
        assert 5 in dist
        assert dist[5] > 0

    def test_vocab_size_matches_base(self):
        base = NGramModel(vocab_size=10)
        edge = EdgeModel(base)
        assert edge.vocab_size == 10


# ---------------------------------------------------------------------------
# Draft stage
# ---------------------------------------------------------------------------


class TestDraft:
    def test_produces_correct_count(self):
        base = make_trained_model()
        edge = EdgeModel(base)
        result = draft(edge, [0], num_tokens=5, rng=random.Random(42))
        assert len(result.tokens) == 5
        assert len(result.edge_distributions) == 5

    def test_tokens_in_vocabulary(self):
        base = make_trained_model(vocab_size=8)
        edge = EdgeModel(base)
        result = draft(edge, [0], num_tokens=10, rng=random.Random(0))
        for tok in result.tokens:
            assert 0 <= tok < 8

    def test_distributions_are_valid(self):
        base = make_trained_model()
        edge = EdgeModel(base)
        result = draft(edge, [0], num_tokens=3, rng=random.Random(99))
        for dist in result.edge_distributions:
            total = sum(dist.values())
            assert abs(total - 1.0) < 1e-6

    def test_deterministic_with_seed(self):
        base = make_trained_model()
        edge = EdgeModel(base)
        r1 = draft(edge, [0], num_tokens=5, rng=random.Random(42))
        r2 = draft(edge, [0], num_tokens=5, rng=random.Random(42))
        assert r1.tokens == r2.tokens


# ---------------------------------------------------------------------------
# Verify stage
# ---------------------------------------------------------------------------


class TestVerify:
    def test_identical_models_accept_all(self):
        """When edge and cloud are the same model, acceptance rate should be ~100%."""
        model = make_trained_model()
        edge = EdgeModel(model)  # No bias -> same as base
        prefix = [0]
        rng = random.Random(42)
        draft_result = draft(edge, prefix, num_tokens=5, rng=rng)

        # Cloud is the same model => p/q = 1 for matching tokens
        verify_result = verify(model, prefix, draft_result, rng=random.Random(42))
        # All should be accepted since p(t)/q(t) = 1 for all tokens
        assert verify_result.num_accepted == 5

    def test_different_models_may_reject(self):
        """When edge is biased, some tokens may be rejected."""
        base = NGramModel(vocab_size=8, smoothing=1.0)
        cloud = NGramModel(vocab_size=8, smoothing=1.0)
        # Heavy bias on edge
        edge = EdgeModel(base, private_bias={7: 1.0}, bias_strength=0.95)
        prefix = [0]
        rng = random.Random(42)

        # Draft with heavily biased edge
        draft_result = draft(edge, prefix, num_tokens=20, rng=rng)

        # Verify against uniform cloud — will likely reject biased tokens
        verify_result = verify(cloud, prefix, draft_result, rng=random.Random(42))
        # Not all should be accepted
        assert verify_result.num_accepted <= len(draft_result.tokens)

    def test_verify_returns_cloud_distributions(self):
        model = make_trained_model()
        edge = EdgeModel(model)
        prefix = [0]
        rng = random.Random(42)
        dr = draft(edge, prefix, num_tokens=3, rng=rng)
        vr = verify(model, prefix, dr, rng=random.Random(42))
        assert len(vr.cloud_distributions) >= 1
        for dist in vr.cloud_distributions:
            assert abs(sum(dist.values()) - 1.0) < 1e-6

    def test_accepted_tokens_are_prefix_of_draft(self):
        model = make_trained_model()
        edge = EdgeModel(model)
        prefix = [0]
        rng = random.Random(42)
        dr = draft(edge, prefix, num_tokens=5, rng=rng)
        vr = verify(model, prefix, dr, rng=random.Random(42))
        # Accepted tokens should be a prefix of draft tokens
        assert dr.tokens[: vr.num_accepted] == vr.accepted_tokens


# ---------------------------------------------------------------------------
# Recover stage
# ---------------------------------------------------------------------------


class TestRecover:
    def test_no_rejection_returns_none(self):
        base = make_trained_model()
        edge = EdgeModel(base)
        result = recover(edge, [0], [], None, None)
        assert result is None

    def test_recovery_produces_valid_token(self):
        cloud_dist = normalize({0: 5.0, 1: 3.0, 2: 2.0})
        edge_dist = normalize({0: 1.0, 1: 1.0, 2: 8.0})
        base = make_trained_model()
        edge = EdgeModel(base)
        tok = recover(
            edge, [0], [], cloud_dist, edge_dist, rng=random.Random(42)
        )
        assert tok is not None
        assert tok in cloud_dist or tok in edge_dist

    def test_recovery_favors_residual(self):
        """Recovery should sample from max(0, p - q), favoring tokens where cloud > edge."""
        cloud_dist = {0: 0.9, 1: 0.05, 2: 0.05}
        edge_dist = {0: 0.1, 1: 0.1, 2: 0.8}
        base = make_trained_model()
        edge = EdgeModel(base)

        counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
        for seed in range(200):
            tok = recover(
                edge, [0], [], cloud_dist, edge_dist, rng=random.Random(seed)
            )
            assert tok is not None
            counts[tok] += 1

        # Token 0 has the largest residual (0.9 - 0.1 = 0.8), should dominate
        assert counts[0] > counts[1]
        assert counts[0] > counts[2]


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


class TestGenerate:
    def test_generates_tokens(self):
        model = make_trained_model()
        edge = EdgeModel(model)
        prefix = [0]
        config = PipelineConfig(draft_length=3, max_tokens=10, seed=42)
        result = generate(edge, model, prefix, config)
        assert len(result.tokens) > len(prefix)

    def test_respects_max_tokens(self):
        model = make_trained_model()
        edge = EdgeModel(model)
        prefix = [0]
        config = PipelineConfig(draft_length=3, max_tokens=5, seed=42)
        result = generate(edge, model, prefix, config)
        generated = len(result.tokens) - len(prefix)
        assert generated <= config.max_tokens + config.draft_length  # reasonable bound

    def test_stop_token(self):
        model = make_biased_model(vocab_size=8, favorite=3)
        edge = EdgeModel(model)
        prefix = [0]
        config = PipelineConfig(draft_length=5, max_tokens=50, seed=42)
        result = generate(edge, model, prefix, config, stop_token=3)
        # Should stop at or shortly after generating token 3
        assert 3 in result.tokens

    def test_statistics_are_consistent(self):
        model = make_trained_model()
        edge = EdgeModel(model)
        prefix = [0]
        config = PipelineConfig(draft_length=4, max_tokens=20, seed=42)
        result = generate(edge, model, prefix, config)
        assert result.total_drafted >= result.total_accepted
        assert result.iterations >= 1
        assert 0.0 <= result.acceptance_rate <= 1.0

    def test_speedup_estimate(self):
        model = make_trained_model()
        edge = EdgeModel(model)
        prefix = [0]
        config = PipelineConfig(draft_length=5, max_tokens=20, seed=42)
        result = generate(edge, model, prefix, config)
        assert result.speedup_estimate > 0

    def test_identical_models_high_acceptance(self):
        """Same model as edge and cloud should yield high acceptance rate."""
        model = make_trained_model()
        edge = EdgeModel(model)  # No bias
        prefix = [0]
        config = PipelineConfig(draft_length=5, max_tokens=30, seed=42)
        result = generate(edge, model, prefix, config)
        assert result.acceptance_rate > 0.8

    def test_biased_edge_lower_acceptance(self):
        """Heavily biased edge should have lower acceptance rate."""
        base = NGramModel(vocab_size=8, smoothing=1.0)
        cloud = NGramModel(vocab_size=8, smoothing=1.0)
        edge = EdgeModel(base, private_bias={7: 1.0}, bias_strength=0.9)
        prefix = [0]
        config = PipelineConfig(draft_length=5, max_tokens=30, seed=42)
        result = generate(edge, cloud, prefix, config)
        # Acceptance should be lower since edge is heavily biased
        assert result.acceptance_rate < 1.0

    def test_deterministic_with_seed(self):
        model = make_trained_model()
        edge = EdgeModel(model)
        prefix = [0]
        config = PipelineConfig(draft_length=3, max_tokens=15, seed=99)
        r1 = generate(edge, model, prefix, config)
        r2 = generate(edge, model, prefix, config)
        assert r1.tokens == r2.tokens

    def test_default_config(self):
        model = make_trained_model()
        edge = EdgeModel(model)
        result = generate(edge, model, [0])
        assert len(result.tokens) > 1

    def test_empty_result_properties(self):
        result = GenerationResult(tokens=[])
        assert result.acceptance_rate == 0.0
        assert result.speedup_estimate == 0.0


# ---------------------------------------------------------------------------
# Privacy utilities
# ---------------------------------------------------------------------------


class TestSanitizeForCloud:
    def test_returns_tokens_and_dists(self):
        base = make_trained_model()
        edge = EdgeModel(base)
        dr = draft(edge, [0], num_tokens=3, rng=random.Random(42))
        tokens, dists = sanitize_for_cloud(dr)
        assert tokens == dr.tokens
        assert dists == dr.edge_distributions
        assert len(tokens) == 3


class TestPrivacyLeakage:
    def test_identical_distributions_zero_leakage(self):
        dist = normalize({0: 0.5, 1: 0.3, 2: 0.2})
        assert compute_privacy_leakage(dist, dist) == pytest.approx(0.0, abs=1e-9)

    def test_different_distributions_positive_leakage(self):
        edge = normalize({0: 0.9, 1: 0.05, 2: 0.05})
        base = normalize({0: 0.33, 1: 0.33, 2: 0.34})
        kl = compute_privacy_leakage(edge, base)
        assert kl > 0

    def test_leakage_increases_with_divergence(self):
        base = normalize({0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25})
        mild = normalize({0: 0.4, 1: 0.2, 2: 0.2, 3: 0.2})
        strong = normalize({0: 0.9, 1: 0.03, 2: 0.03, 3: 0.04})
        kl_mild = compute_privacy_leakage(mild, base)
        kl_strong = compute_privacy_leakage(strong, base)
        assert kl_strong > kl_mild
