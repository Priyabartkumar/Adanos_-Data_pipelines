"""The hybrid social scorer: VADER and Twitter-RoBERTa in a weighted ensemble.

Why both. RoBERTa understands sentence structure, negation and sarcasm, which
lexicon scoring cannot do: "great, another 20% down day" is positive word-by-word
and negative as a sentence. VADER understands the conventions of these sources:
emoji runs, caps, and the slang the lexicon was tuned for, none of which the
transformer saw much of in training. Each covers the other's blind spot.

How they are combined. A straight weighted mean of the two compound scores,
with two adjustments that matter in practice:

  * **Agreement scaling.** When the two models disagree on sign, the result is
    damped. Disagreement means the text is genuinely unclear, and a confident
    number there is worse than a hedged one.
  * **Domain weighting.** The fixed weights favour RoBERTa, which is right for
    ordinary prose and wrong for the posts this pipeline mostly sees. "NVDA is
    going to crush earnings" is bullish, and RoBERTa reads "crush" as violence;
    only the finance lexicon knows better. So when a post is dense in lexicon
    terms, weight shifts toward VADER in proportion. This is what makes the
    custom lexicon actually count instead of being outvoted by a model that has
    never seen the vocabulary.
  * **Reweighting on failure.** If the transformer is unavailable, VADER takes
    the full weight rather than the ensemble silently halving every score.

Both components are kept in `components` on the result so a disagreement can be
investigated after the fact without re-running the models.
"""

from __future__ import annotations

from adanos.config import SentimentConfig, get_settings
from adanos.logging_setup import get_logger
from adanos.schemas import SentimentScore
from adanos.sentiment.transformer_scorer import SocialTransformerScorer
from adanos.sentiment.vader_scorer import VaderScorer, label_for

log = get_logger(__name__)

MODEL_NAME = "hybrid-social"


class HybridSocialScorer:
    """VADER + Twitter-RoBERTa, weighted, for Reddit, X and Polymarket text."""

    name = MODEL_NAME

    def __init__(self, cfg: SentimentConfig | None = None) -> None:
        self._cfg = cfg or get_settings().sentiment
        self._vader = VaderScorer(self._cfg)
        self._transformer = SocialTransformerScorer(self._cfg)
        # Normalise once so configured weights need not sum to 1.
        total = self._cfg.vader_weight + self._cfg.roberta_weight
        self._w_vader = self._cfg.vader_weight / total if total else 0.5
        self._w_roberta = self._cfg.roberta_weight / total if total else 0.5
        self.disagreements = 0
        self.scored = 0

    def score(self, text: str) -> SentimentScore:
        return self.score_batch([text])[0]

    def score_batch(self, texts: list[str]) -> list[SentimentScore]:
        """Score a batch, running the transformer once over all of it."""
        if not texts:
            return []

        vader_scores = self._vader.score_batch(texts)
        transformer_scores = self._transformer.score_batch(texts)

        return [
            self._combine(v, t)
            for v, t in zip(vader_scores, transformer_scores, strict=True)
        ]

    def _combine(self, vader: SentimentScore, transformer: SentimentScore | None) -> SentimentScore:
        self.scored += 1

        if transformer is None:
            # Transformer unavailable: VADER carries the full weight. Flagged in
            # components so a quiet model outage is visible in the data.
            return SentimentScore(
                compound=vader.compound,
                positive=vader.positive,
                negative=vader.negative,
                neutral=vader.neutral,
                label=vader.label,
                model_name=f"{self.name}:vader-only",
                components={"vader": round(vader.compound, 4)},
            )

        w_vader, w_roberta = self._weights_for(vader)
        blended = w_vader * vader.compound + w_roberta * transformer.compound

        # Damp the result when the two models point opposite ways.
        agreement = 1.0
        if vader.compound * transformer.compound < 0:
            self.disagreements += 1
            # Scale by how lopsided the disagreement is: a strong model against a
            # weak one is nearly settled, two strong opposites are not.
            gap = abs(abs(vader.compound) - abs(transformer.compound))
            agreement = 0.5 + 0.5 * min(1.0, gap)
            blended *= agreement

        compound = max(-1.0, min(1.0, blended))
        return SentimentScore(
            compound=compound,
            positive=w_vader * vader.positive + w_roberta * transformer.positive,
            negative=w_vader * vader.negative + w_roberta * transformer.negative,
            neutral=w_vader * vader.neutral + w_roberta * transformer.neutral,
            label=label_for(compound, self._cfg.neutral_band),
            model_name=self.name,
            components={
                "vader": round(vader.compound, 4),
                "roberta": round(transformer.compound, 4),
                "agreement": round(agreement, 4),
                "w_vader": round(w_vader, 3),
                "domain_terms": vader.components.get("domain_terms", 0.0),
            },
        )

    def _weights_for(self, vader: SentimentScore) -> tuple[float, float]:
        """Per-document weights, shifted toward VADER on domain-heavy text.

        The shift saturates: three lexicon terms is already strong evidence that
        this is trading vocabulary, and beyond that more terms say nothing new.
        """
        if not self._cfg.domain_weighting:
            return self._w_vader, self._w_roberta

        hits = vader.components.get("domain_terms", 0.0)
        if hits <= 0:
            return self._w_vader, self._w_roberta

        ceiling = max(self._w_vader, self._cfg.max_domain_vader_weight)
        # 1 term -> a third of the way to the ceiling, 3+ -> all of it.
        progress = min(1.0, hits / 3.0)
        w_vader = self._w_vader + (ceiling - self._w_vader) * progress
        return w_vader, 1.0 - w_vader

    def stats(self) -> dict[str, object]:
        return {
            "scored": self.scored,
            "disagreements": self.disagreements,
            "disagreement_rate": round(self.disagreements / self.scored, 4)
            if self.scored
            else 0.0,
            "transformer_available": self._transformer.available,
            "weights": {"vader": self._w_vader, "roberta": self._w_roberta},
        }
