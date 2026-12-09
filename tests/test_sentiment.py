"""Stage 3: the scoring engine.

The transformer is disabled in these tests (see conftest), which also exercises
the fallback paths: VADER must carry social scoring alone, and news must not
silently stop being scored when FinBERT is missing.
"""

from __future__ import annotations

import pytest

from adanos.config import SentimentConfig
from adanos.schemas import Engagement
from adanos.sentiment.engine import SentimentEngine, _liquidity_damping
from adanos.sentiment.hybrid import HybridSocialScorer
from adanos.sentiment.lexicon import BEARISH, BULLISH, build_lexicon_updates
from adanos.sentiment.vader_scorer import VaderScorer, label_for, preprocess


@pytest.fixture(scope="module")
def vader() -> VaderScorer:
    return VaderScorer(SentimentConfig(enable_transformers=False))


# ----------------------------------------------------------------- the lexicon


def test_lexicon_scores_stay_on_vaders_scale() -> None:
    for term, score in build_lexicon_updates().items():
        assert -4.0 <= score <= 4.0, f"{term} is off VADER's scale at {score}"


def test_bullish_and_bearish_terms_have_the_right_sign() -> None:
    assert all(v > 0 for v in BULLISH.values())
    assert all(v < 0 for v in BEARISH.values())


def test_no_term_is_both_bullish_and_bearish() -> None:
    overlap = set(BULLISH) & set(BEARISH)
    assert overlap == set(), f"contradictory entries: {overlap}"


# ------------------------------------------------------------------- the slang


@pytest.mark.parametrize(
    "text",
    [
        "calls printing, diamond hands",
        "this is going to the moon",
        "loading up, bullish af",
        "beat and raise, upgraded to outperform",
        "tendies incoming",
    ],
)
def test_bullish_slang_scores_positive(vader: VaderScorer, text: str) -> None:
    assert vader.score(text).compound > 0.1, text


@pytest.mark.parametrize(
    "text",
    [
        "puts, this is a rug pull",
        "bagholding since the crash, down bad",
        "guidance cut, downgraded to underperform",
        "dumping everything, paper hands",
        "bankruptcy risk is real here",
    ],
)
def test_bearish_slang_scores_negative(vader: VaderScorer, text: str) -> None:
    assert vader.score(text).compound < -0.1, text


def test_crushing_reads_as_bullish_not_as_a_crushing_defeat(vader: VaderScorer) -> None:
    """VADER's base lexicon gets the market sense of this backwards."""
    assert vader.score("crushing estimates again").compound > 0


def test_market_vocabulary_is_neutralised(vader: VaderScorer) -> None:
    """'Volatility' and 'position' are not opinions."""
    for text in ("volatility is elevated", "opened a position", "hedged my exposure"):
        assert abs(vader.score(text).compound) < 0.35, text


def test_empty_text_is_neutral(vader: VaderScorer) -> None:
    score = vader.score("")
    assert score.compound == 0.0
    assert score.label == "neutral"


# ---------------------------------------------------------------- preprocessing


def test_rocket_emoji_becomes_bullish_vocabulary() -> None:
    assert "bullish" in preprocess("NVDA \U0001F680\U0001F680")


def test_percentage_moves_become_words() -> None:
    assert "gains" in preprocess("up +12% today")
    assert "losses" in preprocess("down -8% today")


def test_cashtags_lose_the_dollar_sign() -> None:
    """Otherwise VADER reads '$' as emphasis punctuation."""
    assert preprocess("$AAPL is up") == "AAPL is up"


def test_urls_are_stripped() -> None:
    assert "http" not in preprocess("see https://example.test/a great writeup")


def test_label_thresholds() -> None:
    assert label_for(0.5) == "bullish"
    assert label_for(-0.5) == "bearish"
    assert label_for(0.01) == "neutral"


# ------------------------------------------------------------------ the ensemble


def test_hybrid_falls_back_to_vader_alone_when_the_transformer_is_absent() -> None:
    """A model outage must not halve every score silently."""
    scorer = HybridSocialScorer(SentimentConfig(enable_transformers=False))
    score = scorer.score("calls printing, to the moon")
    assert score.compound > 0.1
    assert score.model_name.endswith("vader-only")
    assert "roberta" not in score.components


def test_hybrid_weights_are_normalised() -> None:
    """Configured weights need not sum to 1; the scorer normalises them."""
    scorer = HybridSocialScorer(
        SentimentConfig(vader_weight=0.75, roberta_weight=0.25, enable_transformers=False)
    )
    assert scorer._w_vader + scorer._w_roberta == pytest.approx(1.0)
    assert scorer._w_vader == pytest.approx(0.75)


# -------------------------------------------------------------------- routing


@pytest.fixture(scope="module")
def engine() -> SentimentEngine:
    return SentimentEngine(SentimentConfig(enable_transformers=False))


def test_news_routes_to_the_news_model(engine: SentimentEngine, make_doc) -> None:
    doc = make_doc("Apple beats estimates", source="news", kind="headline", channel=None)
    engine.score_document(doc)
    assert engine.routed["news"] >= 1


def test_social_routes_to_the_hybrid(engine: SentimentEngine, make_doc) -> None:
    engine.score_document(make_doc("calls on NVDA"))
    assert engine.routed["social"] >= 1


def test_mixed_batch_is_grouped_by_route(engine: SentimentEngine, make_doc) -> None:
    docs = [
        make_doc("calls on NVDA"),
        make_doc("Boeing cuts guidance", source="news", kind="headline", channel=None),
        make_doc("puts on TSLA"),
    ]
    scores = engine.score_documents(docs)
    assert len(scores) == 3
    assert all(s is not None for s in scores)


def test_batch_order_is_preserved(engine: SentimentEngine, make_doc) -> None:
    """Grouping by route must not reorder the results."""
    docs = [
        make_doc("absolutely bullish, calls printing, to the moon"),
        make_doc("Boeing cuts guidance and warns on deliveries", source="news",
                 kind="headline", channel=None),
        make_doc("dumping everything, rug pull, bankruptcy"),
    ]
    scores = engine.score_documents(docs)
    assert scores[0].compound > 0
    assert scores[2].compound < 0


# ------------------------------------------------------------------ Polymarket


def _market(make_doc, probability: float, direction: int, volume: float = 500_000):
    return make_doc(
        "Market question",
        source="polymarket",
        kind="market",
        channel="business",
        engagement=Engagement(volume_usd=volume),
        meta={"implied_probability": probability, "question_direction": direction},
    )


def test_high_probability_on_a_bullish_question_is_bullish(
    engine: SentimentEngine, make_doc
) -> None:
    assert engine.score_document(_market(make_doc, 0.82, 1)).compound > 0.3


def test_high_probability_on_a_bearish_question_is_bearish(
    engine: SentimentEngine, make_doc
) -> None:
    """'Will TSLA miss deliveries?' at 75% is a bearish statement."""
    assert engine.score_document(_market(make_doc, 0.75, -1)).compound < -0.3


def test_a_coin_flip_market_carries_no_signal(engine: SentimentEngine, make_doc) -> None:
    assert engine.score_document(_market(make_doc, 0.50, 1)).compound == pytest.approx(0.0)


def test_thin_markets_are_damped(engine: SentimentEngine, make_doc) -> None:
    """A 95% price on $150 of volume is one person's opinion."""
    thin = engine.score_document(_market(make_doc, 0.95, 1, volume=150))
    deep = engine.score_document(_market(make_doc, 0.95, 1, volume=500_000))
    assert thin.compound < deep.compound


def test_undirected_question_falls_back_to_text(engine: SentimentEngine, make_doc) -> None:
    """A question whose wording does not say which way 'yes' cuts."""
    doc = _market(make_doc, 0.82, 0)
    score = engine.score_document(doc)
    assert "text-fallback" in score.model_name


def test_market_without_a_price_falls_back_to_text(engine: SentimentEngine, make_doc) -> None:
    doc = make_doc(
        "Will NVDA beat estimates?",
        source="polymarket",
        kind="market",
        channel="business",
        meta={"implied_probability": None, "question_direction": 1},
    )
    assert "text-fallback" in engine.score_document(doc).model_name


def test_liquidity_damping_is_monotonic() -> None:
    values = [_liquidity_damping(v) for v in (50, 100, 1_000, 10_000, 100_000, 1_000_000)]
    assert values == sorted(values)
    assert values[0] == pytest.approx(0.2)
    assert values[-1] == pytest.approx(1.0)


def test_news_is_still_scored_when_finbert_is_missing(
    engine: SentimentEngine, make_doc
) -> None:
    """Losing the news model must not mean losing news coverage."""
    doc = make_doc(
        "Boeing cuts guidance and warns on deliveries",
        source="news",
        kind="headline",
        channel=None,
    )
    score = engine.score_document(doc)
    assert score.compound < 0
    assert score.model_name == "news-fallback-hybrid"
