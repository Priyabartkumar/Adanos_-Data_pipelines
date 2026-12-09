"""How much one mention counts toward a ticker's signal.

A plain average over mentions is the wrong number. A Bloomberg headline and a
one-word reply from a three-follower account are not the same evidence, and
10,000 low-quality posts would otherwise drown out 50 good ones. So each mention
carries a weight, and the signal is a weighted mean.

The weight is a product of four factors, each bounded so none can dominate:

  * **Source credibility** - a configured per-source multiplier. News highest,
    X lowest, because the ratio of considered opinion to noise differs that much.
  * **Engagement** - logarithmic, not linear. A post with 10,000 upvotes is not
    1,000x more meaningful than one with 10; it is maybe 4x. Log compression is
    also what keeps one viral post from setting the whole signal.
  * **Match confidence** - a cashtag match is worth more than a name match that
    barely cleared the context threshold. This carries stage 2's uncertainty
    forward instead of discarding it.
  * **Author quality** - penalties for the shapes that correlate with noise:
    very short text, deleted authors, and follower counts near zero. These are
    applied per source, because what signals noise differs: a Reddit post with
    no author was deleted, while wire copy with no byline is simply normal, and
    penalising the latter would invert the credibility ordering above.

Recency decay is deliberately *not* in this weight. It is applied at read time
in the aggregator, because the same stored mention needs a different decay
depending on whether it is being read in a 5-minute or a 1-day window.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

from adanos.config import AggregationConfig, get_settings
from adanos.schemas import Engagement, ScoredMention, Source

# A single mention can never exceed this weight, however viral.
MAX_WEIGHT = 25.0
MIN_WEIGHT = 0.01


class MentionWeigher:
    """Computes the aggregation weight for a mention."""

    def __init__(self, cfg: AggregationConfig | None = None) -> None:
        self._cfg = cfg or get_settings().aggregation

    def weight(
        self,
        *,
        source: Source,
        engagement: Engagement,
        match_confidence: float,
        text_length: int,
        author: str | None = None,
        kind: str | None = None,
    ) -> float:
        credibility = self._cfg.source_credibility.get(source.value, 0.5)
        factor = credibility
        factor *= self._engagement_factor(engagement, source)
        # Confidence enters as a square root so a 0.5-confidence match is worth
        # ~0.7, not 0.5: an uncertain match is still evidence, just weaker.
        factor *= math.sqrt(max(0.0, min(1.0, match_confidence)))
        factor *= self._quality_factor(text_length, author, engagement, kind, source)
        return max(MIN_WEIGHT, min(MAX_WEIGHT, factor))

    def for_mention(self, mention: ScoredMention) -> float:
        return self.weight(
            source=mention.source,
            engagement=mention.engagement,
            match_confidence=mention.match_confidence,
            text_length=len(mention.text),
            author=mention.author,
            kind=mention.kind.value,
        )

    # ------------------------------------------------------------------ factors

    # Sources whose engagement counters mean something. A headline has no
    # upvotes, so the absence of them is not information about it.
    _ENGAGEMENT_SOURCES = frozenset({Source.REDDIT, Source.X, Source.POLYMARKET})
    # Sources where a missing author means the content was deleted.
    _AUTHORED_SOURCES = frozenset({Source.REDDIT, Source.X})

    def _engagement_factor(self, engagement: Engagement, source: Source) -> float:
        """Log-compressed reach, in roughly 0.5 .. 4.0."""
        magnitude = engagement.magnitude()
        if magnitude <= 0:
            if source not in self._ENGAGEMENT_SOURCES:
                # News carries no engagement counters at all. Discounting it for
                # that would hand the lowest weight to the most credible source.
                return 1.0
            # A brand-new post with no votes yet is not evidence of low quality,
            # so this is a mild discount rather than a penalty.
            return 0.7
        base = max(1.0001, self._cfg.engagement_log_base)
        return 0.5 + min(3.5, math.log(1 + magnitude, base))

    def _quality_factor(
        self,
        text_length: int,
        author: str | None,
        engagement: Engagement,
        kind: str | None,
        source: Source,
    ) -> float:
        """Penalties for the shapes that correlate with noise."""
        factor = 1.0

        # "AAPL 🚀" scores as strongly bullish but says very little. A headline
        # is terse by convention, not by carelessness, so it is exempt.
        if source in self._AUTHORED_SOURCES:
            if text_length < 15:
                factor *= 0.4
            elif text_length < 40:
                factor *= 0.7
            elif text_length > 400:
                # Long posts are usually written-up positions, worth slightly more.
                factor *= 1.15

        # On Reddit and X a missing author means the post was deleted. Wire copy
        # routinely has no byline, which says nothing about its quality.
        if source in self._AUTHORED_SOURCES and author in (
            None,
            "[deleted]",
            "[removed]",
            "AutoModerator",
        ):
            factor *= 0.5

        # An account nobody follows is talking to itself.
        if engagement.followers is not None:
            if engagement.followers < 10:
                factor *= 0.3
            elif engagement.followers < 100:
                factor *= 0.6

        # A top-level submission is a considered post; a reply is a reaction.
        if kind == "comment":
            factor *= 0.8

        return factor


def recency_decay(created_at: datetime, half_life_minutes: float, now: datetime | None = None) -> float:
    """Exponential decay by age. 1.0 at creation, 0.5 after one half-life.

    Half-life rather than a hard cutoff, so the signal moves smoothly instead of
    stepping down as mentions fall out of a window.
    """
    if half_life_minutes <= 0:
        return 1.0
    reference = now or datetime.now(UTC)
    age_minutes = max(0.0, (reference - created_at).total_seconds() / 60.0)
    return float(2 ** (-age_minutes / half_life_minutes))
