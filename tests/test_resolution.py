"""Stage 2: ticker matching and the context check.

The cases here are the ones that decide whether the dataset is usable. A name
match that counts on its own produces a sentiment signal for Apple every time
someone mentions lunch.
"""

from __future__ import annotations

import pytest

from adanos.config import ResolutionConfig
from adanos.resolution.context import ContextChecker
from adanos.resolution.extractor import TickerExtractor
from adanos.resolution.resolver import TickerResolver
from adanos.resolution.universe import TickerEntry, TickerUniverse, strip_corporate_suffix
from adanos.schemas import MatchMethod


@pytest.fixture
def resolver(universe: TickerUniverse) -> TickerResolver:
    return TickerResolver(universe=universe, cfg=ResolutionConfig(universe_file="unused.csv"))


# --------------------------------------------------------------------- universe


def test_strip_corporate_suffix() -> None:
    assert strip_corporate_suffix("Apple Inc.") == "Apple"
    # One suffix is stripped per call, and trailing punctuation goes with it.
    assert strip_corporate_suffix("Alphabet Inc. Class A") == "Alphabet Inc"
    assert strip_corporate_suffix("Shell plc") == "Shell"
    assert strip_corporate_suffix("Nvidia") == "Nvidia"


def test_colliding_names_mark_both_tickers_ambiguous() -> None:
    """Two companies sharing a name cannot be told apart by that name."""
    u = TickerUniverse(
        [
            TickerEntry("AAA", "Acme", aliases=["Shared Name"]),
            TickerEntry("BBB", "Beta", aliases=["Shared Name"]),
        ]
    )
    assert u.is_ambiguous("AAA")
    assert u.is_ambiguous("BBB")


def test_everyday_word_symbols_are_forced_ambiguous() -> None:
    """'IT' is a ticker and also the most common word in English."""
    u = TickerUniverse([TickerEntry("IT", "Gartner")])
    assert u.is_ambiguous("IT")


# -------------------------------------------------------------------- extractor


def test_cashtag_extraction(universe: TickerUniverse) -> None:
    ex = TickerExtractor(universe)
    found = ex.extract("buying $AAPL and $NVDA today")
    assert {c.ticker for c in found} == {"AAPL", "NVDA"}
    assert all(c.method is MatchMethod.CASHTAG for c in found)


def test_cashtag_outside_universe_is_ignored(universe: TickerUniverse) -> None:
    assert ex_tickers(universe, "$ZZZZ mooning") == set()


def test_name_match_requires_whole_word(universe: TickerUniverse) -> None:
    """'Snapchat' must not match a company called 'Snap'."""
    u = TickerUniverse([TickerEntry("SNAP", "Snap", is_ambiguous=True)])
    ex = TickerExtractor(u, min_name_length=4)
    assert ex.extract("I use Snapchat daily") == []


def test_longer_name_wins_over_substring(universe: TickerUniverse) -> None:
    """'Beyond Meat' must beat a bare 'Beyond'."""
    found = TickerExtractor(universe).extract("Beyond Meat earnings were rough")
    assert [c.ticker for c in found] == ["BYND"]


def test_repeated_mentions_collapse_to_one(universe: TickerUniverse) -> None:
    """A post naming Nvidia five times is one mention of Nvidia."""
    found = TickerExtractor(universe).extract("Nvidia Nvidia Nvidia gpu Nvidia")
    assert [c.ticker for c in found] == ["NVDA"]


def test_cashtag_outranks_bare_symbol(universe: TickerUniverse) -> None:
    found = TickerExtractor(universe).extract("$NVDA and NVDA again")
    assert len(found) == 1
    assert found[0].method is MatchMethod.CASHTAG


def ex_tickers(universe: TickerUniverse, text: str) -> set[str]:
    return {c.ticker for c in TickerExtractor(universe).extract(text)}


# ----------------------------------------------------------- the Apple problem


@pytest.mark.parametrize(
    "text",
    [
        "I ate an apple for lunch",
        "making apple pie this weekend",
        "the apple orchard down the road",
        "apple juice is too sweet",
    ],
)
def test_apple_the_fruit_is_rejected(resolver: TickerResolver, make_doc, text: str) -> None:
    assert resolver.resolve(make_doc(text, channel="food")) == []


@pytest.mark.parametrize(
    "text",
    [
        "Apple earnings tomorrow, loading calls",
        "Apple announced the new iPhone and revenue beat estimates",
        "Tim Cook says Apple services revenue hit a record",
    ],
)
def test_apple_the_company_is_accepted(resolver: TickerResolver, make_doc, text: str) -> None:
    assert [m.ticker for m in resolver.resolve(make_doc(text))] == ["AAPL"]


def test_beat_estimates_does_not_trip_the_eat_filter(
    resolver: TickerResolver, make_doc
) -> None:
    """Regression: 'beat estimates' contains 'eat ', which rejected real news.

    The negative-context phrases match on word boundaries for exactly this case.
    """
    doc = make_doc("Apple beat estimates handily", source="news", kind="headline", channel=None)
    assert [m.ticker for m in resolver.resolve(doc)] == ["AAPL"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Took a walk through the Amazon rainforest", []),
        ("AWS growth reaccelerating, Amazon is a buy", ["AMZN"]),
        ("My visa application was denied at the embassy", []),
        ("Visa raised guidance on card volume", ["V"]),
        ("zoom in on the chart", []),
        ("Zoom enterprise seats declining", ["ZM"]),
        ("Nikola Tesla invented the AC motor", []),
        ("Tesla deliveries beat, Elon Musk confirmed", ["TSLA"]),
    ],
)
def test_other_ambiguous_names(
    resolver: TickerResolver, make_doc, text: str, expected: list[str]
) -> None:
    source = "news" if "guidance" in text or "declining" in text else "reddit"
    kind = "headline" if source == "news" else "submission"
    doc = make_doc(text, source=source, kind=kind, channel=None if source == "news" else "stocks")
    assert [m.ticker for m in resolver.resolve(doc)] == expected


def test_cashtag_bypasses_the_context_check(resolver: TickerResolver, make_doc) -> None:
    """Someone who typed a dollar sign has already told us what they meant."""
    matches = resolver.resolve(make_doc("$AAPL", channel="random"))
    assert [m.ticker for m in matches] == ["AAPL"]
    assert matches[0].confidence == 1.0


def test_a_finance_subreddit_alone_cannot_accept_an_ambiguous_name(
    resolver: TickerResolver, make_doc
) -> None:
    """Regression: the channel bonus must not carry a match on its own.

    Otherwise an off-topic post in r/stocks becomes a mention.
    """
    doc = make_doc("just bought a new macbook, love it", channel="stocks")
    assert resolver.resolve(doc) == []


def test_bare_symbol_with_no_context_is_rejected(
    universe: TickerUniverse, make_doc
) -> None:
    """A bare 'IT' in a sentence is not a Gartner mention."""
    resolver = TickerResolver(
        universe=universe,
        cfg=ResolutionConfig(universe_file="unused.csv", min_context_score=2.0),
    )
    doc = make_doc("IT department said no", channel=None, source="x", kind="tweet")
    assert [m.ticker for m in resolver.resolve(doc)] == []


def test_bare_symbol_with_context_is_accepted(resolver: TickerResolver, make_doc) -> None:
    doc = make_doc("NVDA earnings beat, data center revenue up", channel="stocks")
    assert [m.ticker for m in resolver.resolve(doc)] == ["NVDA"]


def test_watchlist_dumps_are_capped(universe: TickerUniverse, make_doc) -> None:
    """A post listing every ticker is not an opinion about any of them."""
    resolver = TickerResolver(
        universe=universe,
        cfg=ResolutionConfig(universe_file="unused.csv", max_mentions_per_doc=3),
    )
    doc = make_doc("$AAPL $NVDA $TSLA $AMZN $V $GME earnings plays")
    assert len(resolver.resolve(doc)) == 3


def test_explain_mode_reports_rejections(resolver: TickerResolver, make_doc) -> None:
    matches = resolver.resolve(make_doc("I ate an apple", channel="food"), keep_rejected=True)
    assert len(matches) == 1
    assert matches[0].rejected is True
    assert "negative_context" in (matches[0].reject_reason or "")


def test_stats_track_match_quality(resolver: TickerResolver, make_doc) -> None:
    resolver.resolve(make_doc("$AAPL to the moon"))
    resolver.resolve(make_doc("I ate an apple", channel="food"))
    stats = resolver.stats.as_dict()
    assert stats["documents"] == 2
    assert stats["accepted"] == 1
    assert stats["rejected"] == 1


# ----------------------------------------------------------------- the checker


def test_context_window_bounds_the_evidence(universe: TickerUniverse) -> None:
    """Finance vocabulary a thousand characters away is a different topic."""
    cfg = ResolutionConfig(universe_file="unused.csv", context_window=20)
    checker = ContextChecker(cfg, universe)
    extractor = TickerExtractor(universe)

    filler = "x" * 300
    text = f"Apple {filler} earnings guidance revenue"
    candidate = next(c for c in extractor.extract(text) if c.ticker == "AAPL")
    from adanos.schemas import DocKind, Source

    verdict = checker.check(candidate, text, source=Source.REDDIT, kind=DocKind.SUBMISSION)
    assert verdict.accepted is False
