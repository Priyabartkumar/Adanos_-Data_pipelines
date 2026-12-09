"""Stage 4 weighting: why one mention counts more than another."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from adanos.aggregation.weights import MAX_WEIGHT, MentionWeigher, recency_decay
from adanos.config import AggregationConfig
from adanos.schemas import Engagement, Source


@pytest.fixture
def weigher() -> MentionWeigher:
    return MentionWeigher(AggregationConfig())


def _w(weigher: MentionWeigher, **kwargs) -> float:
    base = {
        "source": Source.REDDIT,
        "engagement": Engagement(score=100),
        "match_confidence": 1.0,
        "text_length": 200,
        "author": "someone",
        "kind": "submission",
    }
    return weigher.weight(**{**base, **kwargs})


def test_news_outweighs_x(weigher: MentionWeigher) -> None:
    """A headline is better evidence than a random tweet."""
    news = _w(weigher, source=Source.NEWS, engagement=Engagement())
    x = _w(weigher, source=Source.X, engagement=Engagement())
    assert news > x


def test_engagement_is_compressed_not_linear(weigher: MentionWeigher) -> None:
    """10,000 upvotes is not 1,000x the signal of 10."""
    small = _w(weigher, engagement=Engagement(score=10))
    large = _w(weigher, engagement=Engagement(score=10_000))
    assert large > small
    assert large < small * 10, "engagement must not scale linearly"


def test_one_viral_post_cannot_dominate(weigher: MentionWeigher) -> None:
    extreme = _w(weigher, engagement=Engagement(score=50_000_000, views=10**9))
    assert extreme <= MAX_WEIGHT


def test_low_confidence_match_counts_less(weigher: MentionWeigher) -> None:
    """Stage 2's uncertainty has to carry forward, not be discarded."""
    sure = _w(weigher, match_confidence=1.0)
    unsure = _w(weigher, match_confidence=0.5)
    assert unsure < sure


def test_one_word_posts_are_discounted(weigher: MentionWeigher) -> None:
    """'AAPL rocket' scores strongly bullish but says very little."""
    terse = _w(weigher, text_length=10)
    written_up = _w(weigher, text_length=600)
    assert terse < written_up


def test_deleted_authors_are_discounted(weigher: MentionWeigher) -> None:
    assert _w(weigher, author="[deleted]") < _w(weigher, author="someone")


def test_automoderator_is_discounted(weigher: MentionWeigher) -> None:
    assert _w(weigher, author="AutoModerator") < _w(weigher, author="someone")


def test_accounts_with_no_followers_are_discounted(weigher: MentionWeigher) -> None:
    """An account nobody follows is talking to itself."""
    nobody = _w(weigher, source=Source.X, engagement=Engagement(score=1, followers=2))
    somebody = _w(weigher, source=Source.X, engagement=Engagement(score=1, followers=50_000))
    assert nobody < somebody


def test_comments_count_less_than_submissions(weigher: MentionWeigher) -> None:
    assert _w(weigher, kind="comment") < _w(weigher, kind="submission")


def test_weight_is_always_positive(weigher: MentionWeigher) -> None:
    """A zero weight would make a mention vanish from the weighted mean."""
    worst = _w(
        weigher,
        source=Source.X,
        engagement=Engagement(score=0, followers=0),
        match_confidence=0.0,
        text_length=1,
        author="[deleted]",
        kind="comment",
    )
    assert worst > 0


def test_polymarket_volume_feeds_engagement(weigher: MentionWeigher) -> None:
    thin = _w(weigher, source=Source.POLYMARKET, engagement=Engagement(volume_usd=100))
    deep = _w(weigher, source=Source.POLYMARKET, engagement=Engagement(volume_usd=5_000_000))
    assert deep > thin


# ----------------------------------------------------------------------- decay


def test_decay_halves_at_the_half_life() -> None:
    now = datetime.now(UTC)
    assert recency_decay(now, 60, now) == pytest.approx(1.0)
    assert recency_decay(now - timedelta(minutes=60), 60, now) == pytest.approx(0.5)
    assert recency_decay(now - timedelta(minutes=120), 60, now) == pytest.approx(0.25)


def test_decay_is_disabled_by_a_zero_half_life() -> None:
    now = datetime.now(UTC)
    assert recency_decay(now - timedelta(days=30), 0, now) == 1.0


def test_future_timestamps_do_not_amplify() -> None:
    """Clock skew at a source must not make a mention count double."""
    now = datetime.now(UTC)
    assert recency_decay(now + timedelta(hours=5), 60, now) == pytest.approx(1.0)


# ------------------------------------------- source-aware quality penalties


def test_a_headline_is_not_penalised_for_having_no_byline(weigher: MentionWeigher) -> None:
    """Regression: wire copy has no author, and penalising that inverted the
    credibility ordering - news came out weighted below an anonymous tweet."""
    news = _w(weigher, source=Source.NEWS, engagement=Engagement(), author=None,
              kind="headline", text_length=55)
    reddit_deleted = _w(weigher, source=Source.REDDIT, engagement=Engagement(), author=None)
    assert news > reddit_deleted


def test_news_outweighs_a_comparable_social_post(weigher: MentionWeigher) -> None:
    """The configured credibility ordering must survive the quality factors."""
    news = _w(weigher, source=Source.NEWS, engagement=Engagement(), author=None,
              kind="headline", text_length=60)
    tweet = _w(weigher, source=Source.X, engagement=Engagement(score=5, followers=200),
               author="someone", kind="tweet", text_length=60)
    assert news > tweet


def test_a_headline_is_not_penalised_for_being_short(weigher: MentionWeigher) -> None:
    """Headlines are terse by convention; the brevity penalty targets 'AAPL rocket'."""
    short_headline = _w(weigher, source=Source.NEWS, engagement=Engagement(),
                        author=None, kind="headline", text_length=25)
    long_headline = _w(weigher, source=Source.NEWS, engagement=Engagement(),
                       author=None, kind="headline", text_length=90)
    assert short_headline == pytest.approx(long_headline)


def test_a_terse_social_post_is_still_penalised(weigher: MentionWeigher) -> None:
    terse = _w(weigher, source=Source.REDDIT, text_length=8)
    normal = _w(weigher, source=Source.REDDIT, text_length=200)
    assert terse < normal


def test_missing_engagement_is_not_held_against_news(weigher: MentionWeigher) -> None:
    """A headline has no upvotes; the absence is not information about it."""
    news = _w(weigher, source=Source.NEWS, engagement=Engagement(), author=None,
              kind="headline")
    reddit = _w(weigher, source=Source.REDDIT, engagement=Engagement())
    # Both lack engagement, but only the Reddit post is discounted for it.
    assert news / 1.0 > reddit / 0.6
