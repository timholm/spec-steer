"""SpecSteer: Privacy-preserving personalized LLM generation via Draft-Verify-Recover.

An asymmetric edge-cloud framework where:
- The edge model drafts tokens using private user context
- The cloud model verifies reasoning via ratio-based acceptance (no raw data)
- Rejected tokens get local steering recovery on the edge

Based on speculative decoding principles adapted for privacy-preserving personalization.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Protocol, Sequence


# ---------------------------------------------------------------------------
# Token probability distribution
# ---------------------------------------------------------------------------

TokenId = int
Prob = float
Distribution = dict[TokenId, Prob]


def normalize(dist: Distribution) -> Distribution:
    """Normalize a distribution so probabilities sum to 1."""
    total = sum(dist.values())
    if total <= 0:
        return dist
    return {tok: p / total for tok, p in dist.items()}


def sample_from(dist: Distribution, rng: random.Random | None = None) -> TokenId:
    """Sample a single token from a categorical distribution."""
    rng = rng or random.Random()
    tokens = list(dist.keys())
    probs = list(dist.values())
    cumulative = 0.0
    r = rng.random()
    for tok, p in zip(tokens, probs):
        cumulative += p
        if r < cumulative:
            return tok
    return tokens[-1]


# ---------------------------------------------------------------------------
# Model interface
# ---------------------------------------------------------------------------


class LanguageModel(Protocol):
    """Minimal interface for a language model that produces next-token distributions."""

    def next_token_probs(self, token_ids: list[TokenId]) -> Distribution:
        """Return probability distribution over the next token given a prefix."""
        ...

    @property
    def vocab_size(self) -> int: ...


# ---------------------------------------------------------------------------
# Simple n-gram model (useful for testing and demonstration)
# ---------------------------------------------------------------------------


class NGramModel:
    """A simple bigram/unigram language model backed by frequency counts.

    Suitable for testing the pipeline without heavy dependencies.
    """

    def __init__(self, vocab_size: int = 32, smoothing: float = 0.01) -> None:
        self._vocab_size = vocab_size
        self._smoothing = smoothing
        # bigram[prev_token] -> {next_token: count}
        self._bigram: dict[TokenId, dict[TokenId, float]] = {}
        # unigram counts
        self._unigram: dict[TokenId, float] = {}

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def train(self, sequences: list[list[TokenId]]) -> None:
        """Train on a list of token-id sequences."""
        for seq in sequences:
            for tok in seq:
                self._unigram[tok] = self._unigram.get(tok, 0.0) + 1.0
            for i in range(len(seq) - 1):
                prev, nxt = seq[i], seq[i + 1]
                if prev not in self._bigram:
                    self._bigram[prev] = {}
                self._bigram[prev][nxt] = self._bigram[prev].get(nxt, 0.0) + 1.0

    def next_token_probs(self, token_ids: list[TokenId]) -> Distribution:
        if not token_ids:
            return self._unigram_dist()
        prev = token_ids[-1]
        if prev in self._bigram:
            return self._bigram_dist(prev)
        return self._unigram_dist()

    def _unigram_dist(self) -> Distribution:
        dist: Distribution = {}
        for tok in range(self._vocab_size):
            dist[tok] = self._unigram.get(tok, 0.0) + self._smoothing
        return normalize(dist)

    def _bigram_dist(self, prev: TokenId) -> Distribution:
        counts = self._bigram.get(prev, {})
        dist: Distribution = {}
        for tok in range(self._vocab_size):
            dist[tok] = counts.get(tok, 0.0) + self._smoothing
        return normalize(dist)


# ---------------------------------------------------------------------------
# Edge model with private context injection
# ---------------------------------------------------------------------------


class EdgeModel:
    """Edge model that augments a base model with private user context.

    The edge model has access to private data (e.g., user preferences, documents)
    and uses it to bias token generation. The private context never leaves the edge.
    """

    def __init__(
        self,
        base_model: LanguageModel,
        private_bias: Distribution | None = None,
        bias_strength: float = 0.3,
    ) -> None:
        self._base = base_model
        self._private_bias = private_bias or {}
        self._bias_strength = bias_strength

    @property
    def vocab_size(self) -> int:
        return self._base.vocab_size

    def set_private_context(self, bias: Distribution) -> None:
        """Update the private user context (bias towards certain tokens)."""
        self._private_bias = bias

    def next_token_probs(self, token_ids: list[TokenId]) -> Distribution:
        """Produce a distribution blending base model and private context."""
        base_dist = self._base.next_token_probs(token_ids)
        if not self._private_bias:
            return base_dist
        blended: Distribution = {}
        all_tokens = set(base_dist) | set(self._private_bias)
        alpha = self._bias_strength
        for tok in all_tokens:
            base_p = base_dist.get(tok, 0.0)
            bias_p = self._private_bias.get(tok, 0.0)
            blended[tok] = (1.0 - alpha) * base_p + alpha * bias_p
        return normalize(blended)


# ---------------------------------------------------------------------------
# Draft stage
# ---------------------------------------------------------------------------


@dataclass
class DraftResult:
    """Output of the draft stage: a sequence of speculative tokens with their probs."""

    tokens: list[TokenId]
    edge_distributions: list[Distribution]


def draft(
    edge_model: EdgeModel,
    prefix: list[TokenId],
    num_tokens: int,
    rng: random.Random | None = None,
) -> DraftResult:
    """Draft `num_tokens` speculative tokens from the edge model.

    The edge model uses private context to personalize the draft.
    No private data leaves this function.
    """
    rng = rng or random.Random()
    tokens: list[TokenId] = []
    distributions: list[Distribution] = []
    context = list(prefix)

    for _ in range(num_tokens):
        dist = edge_model.next_token_probs(context)
        tok = sample_from(dist, rng)
        tokens.append(tok)
        distributions.append(dist)
        context.append(tok)

    return DraftResult(tokens=tokens, edge_distributions=distributions)


# ---------------------------------------------------------------------------
# Verify stage (ratio-based acceptance)
# ---------------------------------------------------------------------------


@dataclass
class VerifyResult:
    """Result of cloud verification."""

    accepted_tokens: list[TokenId]
    num_accepted: int
    cloud_distributions: list[Distribution]
    first_rejected_cloud_dist: Distribution | None


def verify(
    cloud_model: LanguageModel,
    prefix: list[TokenId],
    draft_result: DraftResult,
    rng: random.Random | None = None,
) -> VerifyResult:
    """Verify drafted tokens using ratio-based speculative decoding acceptance.

    The cloud model sees only the token ids (not the raw private data).
    For each drafted token t with edge probability q(t) and cloud probability p(t),
    the token is accepted with probability min(1, p(t) / q(t)).

    This is the standard speculative decoding acceptance criterion that preserves
    the cloud model's output distribution in expectation.
    """
    rng = rng or random.Random()
    accepted: list[TokenId] = []
    cloud_dists: list[Distribution] = []
    first_rejected_cloud_dist: Distribution | None = None
    context = list(prefix)

    for i, tok in enumerate(draft_result.tokens):
        cloud_dist = cloud_model.next_token_probs(context)
        cloud_dists.append(cloud_dist)

        edge_dist = draft_result.edge_distributions[i]
        p_cloud = cloud_dist.get(tok, 0.0)
        q_edge = edge_dist.get(tok, 1e-10)

        accept_prob = min(1.0, p_cloud / q_edge)

        if rng.random() < accept_prob:
            accepted.append(tok)
            context.append(tok)
        else:
            # Rejection — compute the residual distribution for recovery
            first_rejected_cloud_dist = cloud_dist
            break

    return VerifyResult(
        accepted_tokens=accepted,
        num_accepted=len(accepted),
        cloud_distributions=cloud_dists,
        first_rejected_cloud_dist=first_rejected_cloud_dist,
    )


# ---------------------------------------------------------------------------
# Recover stage (local steering)
# ---------------------------------------------------------------------------


def recover(
    edge_model: EdgeModel,
    prefix: list[TokenId],
    accepted_tokens: list[TokenId],
    cloud_dist: Distribution | None,
    edge_dist_at_rejection: Distribution | None,
    rng: random.Random | None = None,
) -> TokenId | None:
    """Recover from a rejection by sampling from the adjusted residual distribution.

    When a token is rejected, we sample from the residual distribution:
        r(t) = max(0, p_cloud(t) - q_edge(t)) normalized

    This ensures the overall accepted distribution matches the cloud model,
    while the actual recovery sampling happens locally on the edge, preserving
    privacy of the private context.

    If all tokens were accepted (no rejection), returns None.
    """
    if cloud_dist is None or edge_dist_at_rejection is None:
        return None

    rng = rng or random.Random()

    # Build residual distribution: max(0, p(t) - q(t))
    residual: Distribution = {}
    all_tokens = set(cloud_dist) | set(edge_dist_at_rejection)
    for tok in all_tokens:
        p = cloud_dist.get(tok, 0.0)
        q = edge_dist_at_rejection.get(tok, 0.0)
        diff = max(0.0, p - q)
        if diff > 0:
            residual[tok] = diff

    if not residual:
        # Fallback: sample from cloud distribution directly
        return sample_from(cloud_dist, rng)

    residual = normalize(residual)
    return sample_from(residual, rng)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Configuration for the SpecSteer pipeline."""

    draft_length: int = 5
    max_tokens: int = 50
    seed: int | None = None


@dataclass
class GenerationResult:
    """Result of a full SpecSteer generation run."""

    tokens: list[TokenId]
    total_drafted: int = 0
    total_accepted: int = 0
    total_recovered: int = 0
    iterations: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.total_drafted == 0:
            return 0.0
        return self.total_accepted / self.total_drafted

    @property
    def speedup_estimate(self) -> float:
        """Rough speedup estimate: accepted_tokens / iterations.

        In speculative decoding, each iteration requires one cloud forward pass.
        Without speculation, each token requires one cloud forward pass.
        So speedup ~ tokens_generated / cloud_forward_passes.
        """
        if self.iterations == 0:
            return 0.0
        return len(self.tokens) / self.iterations


def generate(
    edge_model: EdgeModel,
    cloud_model: LanguageModel,
    prefix: list[TokenId],
    config: PipelineConfig | None = None,
    stop_token: TokenId | None = None,
) -> GenerationResult:
    """Run the full Draft-Verify-Recover pipeline.

    1. Edge model drafts `draft_length` tokens using private context.
    2. Cloud model verifies each token via ratio-based acceptance.
       Only token IDs are sent (no private data).
    3. On rejection, edge recovers by sampling from the residual distribution.
    4. Repeat until `max_tokens` generated or `stop_token` encountered.
    """
    config = config or PipelineConfig()
    rng = random.Random(config.seed) if config.seed is not None else random.Random()

    result = GenerationResult(tokens=list(prefix))
    generated_count = 0

    while generated_count < config.max_tokens:
        result.iterations += 1

        # --- DRAFT ---
        draft_result = draft(
            edge_model, result.tokens, config.draft_length, rng
        )
        result.total_drafted += len(draft_result.tokens)

        # --- VERIFY ---
        verify_result = verify(
            cloud_model, result.tokens, draft_result, rng
        )
        result.total_accepted += verify_result.num_accepted

        # Add accepted tokens
        result.tokens.extend(verify_result.accepted_tokens)
        generated_count += verify_result.num_accepted

        # Check for stop token in accepted
        if stop_token is not None and stop_token in verify_result.accepted_tokens:
            break

        if generated_count >= config.max_tokens:
            break

        # --- RECOVER ---
        edge_dist_at_rejection = None
        if verify_result.num_accepted < len(draft_result.tokens):
            rejection_idx = verify_result.num_accepted
            edge_dist_at_rejection = draft_result.edge_distributions[rejection_idx]

        recovery_token = recover(
            edge_model,
            result.tokens,
            verify_result.accepted_tokens,
            verify_result.first_rejected_cloud_dist,
            edge_dist_at_rejection,
            rng,
        )

        if recovery_token is not None:
            result.tokens.append(recovery_token)
            result.total_recovered += 1
            generated_count += 1

            if stop_token is not None and recovery_token == stop_token:
                break

        # If all drafted tokens were accepted and no recovery needed,
        # we still continue to generate more.

    return result


# ---------------------------------------------------------------------------
# Privacy utilities
# ---------------------------------------------------------------------------


def sanitize_for_cloud(
    draft_result: DraftResult,
) -> tuple[list[TokenId], list[Distribution]]:
    """Extract only the information sent to the cloud: token IDs and edge probs.

    The raw private context, user documents, and any private bias information
    stay on the edge. Only the sampled token IDs and the edge probability
    distributions (needed for ratio-based verification) are transmitted.
    """
    return draft_result.tokens, draft_result.edge_distributions


def compute_privacy_leakage(
    edge_dist: Distribution, base_dist: Distribution
) -> float:
    """Estimate information leakage from edge distributions via KL divergence.

    Measures KL(edge || base) — how much the edge distribution diverges from
    a distribution without private context. Lower values mean less leakage.
    """
    kl = 0.0
    for tok, p in edge_dist.items():
        if p <= 0:
            continue
        q = base_dist.get(tok, 1e-10)
        kl += p * math.log(p / q)
    return max(0.0, kl)
