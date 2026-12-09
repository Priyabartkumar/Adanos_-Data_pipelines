"""The scoring engine: routes a document to the right model and returns scores.

Routing is by source, because the sources are different kinds of language:

  * Reddit, X      -> hybrid social scorer (VADER + Twitter-RoBERTa)
  * News headlines -> financial transformer (FinBERT or our fine-tune)
  * Polymarket     -> the market's own price, with the question's direction
                      deciding the sign; the text scorer only breaks ties

Polymarket deserves the explanation. A market at 0.82 on "Will NVDA beat Q3
estimates?" is an 82%-confident bullish statement, and no text model reading the
question will recover that, because the number is the opinion. So the price maps
to sentiment directly: probability is centred on 0.5 and scaled to -1..+1, then
signed by whether a "Yes" is good or bad for the asset. Markets whose wording
gives no clear direction fall back to scoring the question as social text.

Scoring is batched per route, which is what keeps the transformer affordable:
one forward pass over 32 headlines instead of 32 passes over one.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from adanos.config import SentimentConfig, get_settings
from adanos.logging_setup import get_logger
from adanos.schemas import DocKind, RawDocument, SentimentScore, Source
from adanos.sentiment.hybrid import HybridSocialScorer
from adanos.sentiment.transformer_scorer import NewsTransformerScorer
from adanos.sentiment.vader_scorer import label_for

log = get_logger(__name__)

MARKET_MODEL = "polymarket-implied"


class SentimentEngine:
    """Scores documents, choosing the model per source."""

    def __init__(self, cfg: SentimentConfig | None = None) -> None:
        self._cfg = cfg or get_settings().sentiment
        self._social = HybridSocialScorer(self._cfg)
        self._news = NewsTransformerScorer(self._cfg)
        self.routed: Counter[str] = Counter()

    # ------------------------------------------------------------------- public

    def score_document(self, doc: RawDocument) -> SentimentScore:
        return self.score_documents([doc])[0]

    def score_documents(self, docs: list[RawDocument]) -> list[SentimentScore]:
        """Score a mixed batch, grouping by route so each model runs once."""
        if not docs:
            return []

        groups: dict[str, list[int]] = defaultdict(list)
        for index, doc in enumerate(docs):
            groups[self._route_for(doc)].append(index)

        scores: list[SentimentScore | None] = [None] * len(docs)

        for route, indices in groups.items():
            self.routed[route] += len(indices)
            if route == "news":
                self._score_news([docs[i] for i in indices], indices, scores)
            elif route == "market":
                self._score_markets([docs[i] for i in indices], indices, scores)
            else:
                self._score_social([docs[i] for i in indices], indices, scores)

        # Every index is filled by one of the three branches above.
        return [s if s is not None else _neutral("unrouted") for s in scores]

    # ------------------------------------------------------------------ routing

    @staticmethod
    def _route_for(doc: RawDocument) -> str:
        if doc.source is Source.NEWS or doc.kind is DocKind.HEADLINE:
            return "news"
        if doc.source is Source.POLYMARKET and doc.kind is DocKind.MARKET:
            return "market"
        return "social"

    # ------------------------------------------------------------------ scoring

    def _score_social(
        self,
        docs: list[RawDocument],
        indices: list[int],
        out: list[SentimentScore | None],
    ) -> None:
        texts = [doc.full_text() for doc in docs]
        for position, score in zip(indices, self._social.score_batch(texts), strict=True):
            out[position] = score

    def _score_news(
        self,
        docs: list[RawDocument],
        indices: list[int],
        out: list[SentimentScore | None],
    ) -> None:
        """Score headlines with the financial model, VADER as the fallback.

        The headline alone is scored, not headline plus summary: the summary
        dilutes the tone the model is good at reading, and the headline is what
        the market reacts to.
        """
        texts = [self._headline_of(doc) for doc in docs]
        results = self._news.score_batch(texts)

        missing = [i for i, score in enumerate(results) if score is None]
        if missing:
            # FinBERT unavailable: fall back rather than dropping news entirely.
            log.warning("engine.news_model_unavailable", count=len(missing))
            fallback = self._social.score_batch([texts[i] for i in missing])
            for slot, score in zip(missing, fallback, strict=True):
                results[slot] = SentimentScore(
                    compound=score.compound,
                    positive=score.positive,
                    negative=score.negative,
                    neutral=score.neutral,
                    label=score.label,
                    model_name="news-fallback-hybrid",
                    components=score.components,
                )

        for position, score in zip(indices, results, strict=True):
            out[position] = score

    @staticmethod
    def _headline_of(doc: RawDocument) -> str:
        headline = doc.meta.get("headline") or doc.title
        return str(headline) if headline else doc.text

    def _score_markets(
        self,
        docs: list[RawDocument],
        indices: list[int],
        out: list[SentimentScore | None],
    ) -> None:
        """Price-driven scoring, with a text fallback for undirected questions."""
        needs_text: list[int] = []
        text_docs: list[RawDocument] = []

        for position, doc in zip(indices, docs, strict=True):
            probability = _as_probability(doc.meta.get("implied_probability"))
            direction = doc.meta.get("question_direction")
            direction = int(direction) if isinstance(direction, (int, float)) else 0

            if probability is None or direction == 0:
                # No price, or a question whose wording does not say which way a
                # "Yes" cuts. Score the question text instead.
                needs_text.append(position)
                text_docs.append(doc)
                continue

            out[position] = self._market_score(probability, direction, doc)

        if text_docs:
            texts = [doc.full_text() for doc in text_docs]
            for position, score in zip(needs_text, self._social.score_batch(texts), strict=True):
                out[position] = SentimentScore(
                    compound=score.compound,
                    positive=score.positive,
                    negative=score.negative,
                    neutral=score.neutral,
                    label=score.label,
                    model_name=f"{MARKET_MODEL}:text-fallback",
                    components=score.components,
                )

    def _market_score(
        self, probability: float, direction: int, doc: RawDocument
    ) -> SentimentScore:
        """Turn an implied probability into a signed sentiment.

        A probability of 0.5 is no information, so it maps to 0. Deviation from
        0.5 is scaled to the full range and signed by the question's direction.
        Thin markets are damped: a 0.9 on $200 of volume is one person's opinion,
        not a consensus.
        """
        edge = (probability - 0.5) * 2.0
        compound = max(-1.0, min(1.0, edge * direction))

        volume = doc.engagement.volume_usd or 0.0
        liquidity_factor = _liquidity_damping(volume)
        compound *= liquidity_factor

        confidence = abs(probability - 0.5) * 2.0
        return SentimentScore(
            compound=compound,
            positive=max(0.0, compound),
            negative=max(0.0, -compound),
            neutral=1.0 - abs(compound),
            label=label_for(compound, self._cfg.neutral_band),
            model_name=MARKET_MODEL,
            components={
                "implied_probability": round(probability, 4),
                "question_direction": float(direction),
                "liquidity_factor": round(liquidity_factor, 4),
                "market_confidence": round(confidence, 4),
            },
        )

    # -------------------------------------------------------------------- stats

    def stats(self) -> dict[str, object]:
        return {
            "routed": dict(self.routed),
            "social": self._social.stats(),
            "news_model_available": self._news.available,
        }


def _as_probability(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        probability = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not 0.0 <= probability <= 1.0:
        return None
    return probability


def _liquidity_damping(volume_usd: float) -> float:
    """Scale a market's signal by how much money stands behind it.

    Full weight above $100k of volume, half around $1k, near zero below $100.
    """
    if volume_usd <= 100:
        return 0.2
    if volume_usd >= 100_000:
        return 1.0
    # Log-linear between the two anchors.
    span = math.log10(100_000) - math.log10(100)
    position = (math.log10(volume_usd) - math.log10(100)) / span
    return 0.2 + 0.8 * position


def _neutral(model_name: str) -> SentimentScore:
    return SentimentScore(compound=0.0, neutral=1.0, label="neutral", model_name=model_name)
