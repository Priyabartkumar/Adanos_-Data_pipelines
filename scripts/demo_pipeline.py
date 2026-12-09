"""End-to-end demonstration with no external services.

Runs the real code path — collector output -> Redis Streams -> resolve -> score
-> weigh -> aggregate -> the API's answer — against an in-memory Redis and an
in-memory aggregation, so the wiring can be checked without Postgres, Redis or
API credentials.

    python scripts/demo_pipeline.py
    python scripts/demo_pipeline.py --no-transformers   # lexicon only, much faster

What it does not cover: the SQL in writer.py and aggregator.py, which needs a
real Postgres. Everything else here is the production path.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _sample_documents() -> list[dict]:
    """Documents shaped exactly as the four collectors emit them."""
    now = datetime.now(UTC)
    return [
        # --- Reddit ---------------------------------------------------------
        dict(source="reddit", kind="submission", source_id="t3_1",
             title="NVDA earnings play", channel="wallstreetbets", author="trader1",
             text="loading up on $NVDA calls, data center revenue is going to crush estimates",
             created_at=now - timedelta(minutes=5), engagement=dict(score=2400, comments=310)),
        dict(source="reddit", kind="comment", source_id="t1_2",
             channel="wallstreetbets", author="trader2",
             text="agreed, NVDA guidance has been sandbagged every quarter",
             created_at=now - timedelta(minutes=4), engagement=dict(score=85)),
        dict(source="reddit", kind="submission", source_id="t3_3",
             title="Apple pie recipe", channel="food", author="cook",
             text="I ate an apple and then made apple pie, delicious",
             created_at=now - timedelta(minutes=30), engagement=dict(score=500)),
        dict(source="reddit", kind="submission", source_id="t3_4",
             title="TSLA is done", channel="stocks", author="bear1",
             text="dumping my TSLA, deliveries will miss and margins are deteriorating",
             created_at=now - timedelta(minutes=20), engagement=dict(score=640, comments=190)),
        # --- X --------------------------------------------------------------
        dict(source="x", kind="tweet", source_id="x_1", author="quantguy", channel="batch:0",
             text="$NVDA breaking out, bullish setup into earnings",
             created_at=now - timedelta(minutes=2),
             engagement=dict(score=410, shares=95, followers=48000),
             meta=dict(cashtags=["NVDA"])),
        dict(source="x", kind="tweet", source_id="x_2", author="nobody", channel="batch:0",
             text="$NVDA to zero lol", created_at=now - timedelta(minutes=1),
             engagement=dict(score=0, followers=3), meta=dict(cashtags=["NVDA"])),
        # --- News -----------------------------------------------------------
        dict(source="news", kind="headline", source_id="news_1",
             channel="https://example.test/rss",
             title="Nvidia beats estimates and raises guidance on AI demand",
             text="Nvidia beats estimates and raises guidance on AI demand",
             created_at=now - timedelta(minutes=12),
             meta=dict(headline="Nvidia beats estimates and raises guidance on AI demand",
                       publisher="Example Wire")),
        dict(source="news", kind="headline", source_id="news_2",
             channel="https://example.test/rss",
             title="Tesla cuts guidance as deliveries miss estimates",
             text="Tesla cuts guidance as deliveries miss estimates",
             created_at=now - timedelta(minutes=25),
             meta=dict(headline="Tesla cuts guidance as deliveries miss estimates",
                       publisher="Example Wire")),
        # --- Polymarket -----------------------------------------------------
        dict(source="polymarket", kind="market", source_id="mkt_1:0.84",
             channel="earnings", title="Will NVDA beat Q4 estimates?",
             text="Will NVDA beat Q4 estimates?", created_at=now - timedelta(minutes=3),
             engagement=dict(volume_usd=820_000),
             meta=dict(implied_probability=0.84, question_direction=1,
                       market_id="mkt_1", question="Will NVDA beat Q4 estimates?")),
        dict(source="polymarket", kind="market", source_id="mkt_2:0.71",
             channel="earnings", title="Will TSLA miss delivery targets?",
             text="Will TSLA miss delivery targets?", created_at=now - timedelta(minutes=3),
             engagement=dict(volume_usd=310_000),
             meta=dict(implied_probability=0.71, question_direction=-1,
                       market_id="mkt_2", question="Will TSLA miss delivery targets?")),
    ]


async def main(no_transformers: bool) -> int:
    if no_transformers:
        os.environ["ADANOS_SENTIMENT__ENABLE_TRANSFORMERS"] = "false"
    os.environ.setdefault("ADANOS_LOG_LEVEL", "WARNING")

    try:
        import fakeredis
    except ImportError:
        print("this demo needs fakeredis:  pip install fakeredis", file=sys.stderr)
        return 1

    from adanos.aggregation.weights import MentionWeigher, recency_decay
    from adanos.bus.streams import RawStreamConsumer, RawStreamProducer
    from adanos.config import get_settings
    from adanos.resolution.resolver import TickerResolver
    from adanos.schemas import RawDocument
    from adanos.sentiment.engine import SentimentEngine

    settings = get_settings()
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)

    # ---------------- stage 1: collectors publish to the queue --------------
    producer = RawStreamProducer(redis=redis)
    documents = [RawDocument.model_validate(d) for d in _sample_documents()]
    published = await producer.publish_many(documents)
    # Re-publishing the same page, as a poll overlap would.
    re_published = await producer.publish_many(documents)

    print("=" * 76)
    print("STAGE 1  INGESTION")
    print("=" * 76)
    print(f"  collected          {len(documents)} documents from 4 sources")
    print(f"  published to queue {published}")
    print(f"  re-poll published  {re_published}  (dedupe suppressed {producer.deduped})")

    # ---------------- stage 2 + 3: the worker drains the queue --------------
    consumer = RawStreamConsumer("demo-worker", redis=redis)
    await consumer.ensure_group()
    messages = await consumer.read(count=100, block_ms=50)

    resolver = TickerResolver()
    engine = SentimentEngine()
    weigher = MentionWeigher()

    queued = [m.document for m in messages if m.document is not None]
    resolved = resolver.resolve_batch(queued)

    print()
    print("=" * 76)
    print("STAGE 2  ENTITY & CONTEXT RESOLUTION")
    print("=" * 76)
    print(f"  read off queue     {len(queued)}")
    print(f"  matched to tickers {len(resolved)}")
    for doc in queued:
        matches = next((m for d, m in resolved if d.source_id == doc.source_id), [])
        verdict = (
            ", ".join(f"{m.ticker}({m.method.value[:4]} {m.confidence:.2f})" for m in matches)
            if matches
            else "-- no ticker --"
        )
        print(f"    {doc.source.value:<11} {verdict:<34} {doc.full_text()[:30]!r}")

    scores = engine.score_documents([d for d, _ in resolved])

    print()
    print("=" * 76)
    print("STAGE 3  HYBRID SENTIMENT SCORING")
    print("=" * 76)
    print(f"  {'ticker':<7} {'score':>7} {'label':<8} {'model':<24} {'weight':>7}")
    mentions: list[tuple[str, float, float, datetime, str]] = []
    for (doc, matches), score in zip(resolved, scores, strict=True):
        text = doc.full_text()
        for match in matches:
            weight = weigher.weight(
                source=doc.source,
                engagement=doc.engagement,
                match_confidence=match.confidence,
                text_length=len(text),
                author=doc.author,
                kind=doc.kind.value,
            )
            mentions.append((match.ticker, score.compound, weight, doc.created_at, doc.source.value))
            print(
                f"  {match.ticker:<7} {score.compound:+7.3f} {score.label:<8} "
                f"{score.model_name[:24]:<24} {weight:7.2f}"
            )

    # ---------------- stage 4: aggregate into one signal per ticker ---------
    half_life = settings.aggregation.half_life_minutes
    band = settings.sentiment.neutral_band
    now = datetime.now(UTC)

    totals: dict[str, dict] = defaultdict(
        lambda: {"num": 0.0, "den": 0.0, "n": 0, "raw": 0.0,
                 "bull": 0, "bear": 0, "neu": 0, "src": defaultdict(float)}
    )
    for ticker, compound, weight, created_at, source in mentions:
        decayed = weight * recency_decay(created_at, half_life, now)
        bucket = totals[ticker]
        bucket["num"] += compound * decayed
        bucket["den"] += decayed
        bucket["raw"] += compound
        bucket["n"] += 1
        bucket["src"][source] += decayed
        if compound > band:
            bucket["bull"] += 1
        elif compound < -band:
            bucket["bear"] += 1
        else:
            bucket["neu"] += 1

    print()
    print("=" * 76)
    print("STAGE 4  AGGREGATION  ->  what GET /sentiment/{ticker} returns")
    print("=" * 76)
    for ticker in sorted(totals, key=lambda t: -abs(totals[t]["num"] / max(totals[t]["den"], 1e-9))):
        b = totals[ticker]
        weighted = b["num"] / b["den"] if b["den"] else 0.0
        unweighted = b["raw"] / b["n"] if b["n"] else 0.0
        label = "bullish" if weighted > band else "bearish" if weighted < -band else "neutral"
        top_source_share = max(b["src"].values()) / b["den"] if b["den"] else 0.0
        by_source = " ".join(f"{s}:{w / b['den']:.0%}" for s, w in sorted(b["src"].items()))
        print(f"  {ticker}")
        print(f"    sentiment      {weighted:+.4f}  ({label})")
        print(f"    unweighted     {unweighted:+.4f}  <- what a plain average would say")
        print(f"    mentions       {b['n']}  (bull {b['bull']} / bear {b['bear']} / neutral {b['neu']})")
        print(f"    weight share   {by_source}")
        print(f"    concentration  {top_source_share:.2f}")
        print(f"    confident      {b['n'] >= settings.aggregation.min_mentions_for_signal}")

    print()
    print("=" * 76)
    print("COUNTERS")
    print("=" * 76)
    print("  resolver  ", resolver.stats.as_dict())
    print("  sentiment ", engine.stats())

    await consumer.ack([m.message_id for m in messages])
    await consumer.close()
    await producer.close()
    await redis.aclose()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-transformers",
        action="store_true",
        help="Lexicon-only scoring: no model download, much faster.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.no_transformers)))
