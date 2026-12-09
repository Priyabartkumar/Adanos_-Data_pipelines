"""Command-line entry point for every part of the pipeline.

    python -m adanos migrate                 # create the schema
    python -m adanos load-tickers            # push the CSV universe into Postgres
    python -m adanos collect                 # run all enabled collectors
    python -m adanos collect --source reddit # run one
    python -m adanos backfill reddit --days 30
    python -m adanos work --workers 2        # resolve + score + store
    python -m adanos rollup --loop           # aggregate into signals
    python -m adanos serve                   # the API
    python -m adanos score "NVDA to the moon" --dry-run
    python -m adanos resolve "I ate an apple" --explain

Each subcommand runs one stage, so a stage can be scaled, restarted or debugged
on its own. `score` and `resolve` need no database or Redis at all, which makes
them the fastest way to check a lexicon or context change.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime

from adanos import __version__, db
from adanos.config import get_settings
from adanos.logging_setup import get_logger, setup_logging

log = get_logger("cli")


# --------------------------------------------------------------------- commands


async def cmd_migrate(args: argparse.Namespace) -> int:
    applied = await db.apply_migrations(args.sql_dir)
    print(f"applied {len(applied)} migration file(s): {', '.join(applied) or 'none'}")
    await db.dispose_engine()
    return 0


async def cmd_load_tickers(args: argparse.Namespace) -> int:
    from adanos.resolution.universe import TickerUniverse

    path = args.file or get_settings().resolution.universe_file
    universe = TickerUniverse.load(path)
    count = await universe.sync_to_db()
    print(f"loaded {count} tickers from {path}")
    await db.dispose_engine()
    return 0


async def cmd_collect(args: argparse.Namespace) -> int:
    from adanos.collectors.runner import CollectorRunner

    runner = CollectorRunner()
    sources = args.source or None
    if args.once:
        collectors = runner.build(only=sources)
        total = 0
        for collector in collectors:
            await collector.setup()
            try:
                total += await collector.poll_once()
            finally:
                await collector.teardown()
            print(f"{collector.source.value}: {json.dumps(collector.stats.as_dict())}")
        await runner.close()
        print(f"published {total} documents")
        return 0

    await runner.run(only=sources)
    return 0


async def cmd_backfill(args: argparse.Namespace) -> int:
    from adanos.collectors.runner import CollectorRunner

    runner = CollectorRunner()
    published = await runner.backfill(
        source=args.source,
        days=args.days,
        channel=args.channel,
        max_pages=args.max_pages,
    )
    print(f"backfilled {published} documents from {args.source}")
    await db.dispose_engine()
    return 0


async def cmd_work(args: argparse.Namespace) -> int:
    from adanos.pipeline.worker import run_workers

    await run_workers(count=args.workers, with_rollup=not args.no_rollup)
    return 0


async def cmd_rollup(args: argparse.Namespace) -> int:
    from adanos.aggregation.aggregator import SignalAggregator

    aggregator = SignalAggregator()
    if args.loop:
        from adanos.pipeline.worker import RollupScheduler

        await RollupScheduler().run()
        return 0

    written = await aggregator.rollup_all()
    print(json.dumps(written, indent=2))
    await db.dispose_engine()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "adanos.api.main:app",
        host=args.host or cfg.api.host,
        port=args.port or cfg.api.port,
        reload=args.reload,
        workers=1 if args.reload else args.workers,
        log_config=None,
    )
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    """Run stage 2 on one piece of text and show every decision."""
    from adanos.resolution.resolver import TickerResolver
    from adanos.schemas import DocKind, RawDocument, Source

    resolver = TickerResolver()
    doc = RawDocument(
        source=Source(args.source),
        kind=DocKind(args.kind),
        source_id="cli",
        text=args.text,
        created_at=datetime.now(UTC),
        channel=args.channel,
    )
    matches = resolver.resolve(doc, keep_rejected=args.explain)

    if not matches:
        print("no ticker matches")
        return 0

    for match in matches:
        verdict = "REJECTED" if match.rejected else "accepted"
        print(
            f"{match.ticker:<8} {verdict:<9} "
            f"method={match.method.value:<13} "
            f"confidence={match.confidence:.2f} "
            f"context={match.context_score:.1f} "
            f"matched={match.matched_text!r}"
        )
        if match.rejected:
            print(f"{'':<8} reason: {match.reject_reason}")
        elif match.context_keywords:
            print(f"{'':<8} keywords: {', '.join(match.context_keywords[:6])}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """Run stage 3 on one piece of text and show each model's contribution."""
    from adanos.schemas import DocKind, RawDocument, Source
    from adanos.sentiment.engine import SentimentEngine

    engine = SentimentEngine()
    doc = RawDocument(
        source=Source(args.source),
        kind=DocKind(args.kind),
        source_id="cli",
        text=args.text,
        title=args.text if args.kind == "headline" else None,
        created_at=datetime.now(UTC),
    )
    score = engine.score_document(doc)
    print(
        json.dumps(
            {
                "text": args.text,
                "route": args.source,
                "compound": round(score.compound, 4),
                "label": score.label,
                "model": score.model_name,
                "components": score.components,
                "positive": round(score.positive, 4),
                "negative": round(score.negative, 4),
                "neutral": round(score.neutral, 4),
            },
            indent=2,
        )
    )
    return 0


async def cmd_signal(args: argparse.Namespace) -> int:
    """Read the finished signal for a ticker, straight from the aggregator."""
    from adanos.aggregation.aggregator import SignalAggregator

    point = await SignalAggregator().live_signal(args.ticker.upper(), args.window)
    if point is None:
        print(f"no mentions for {args.ticker.upper()} in the last {args.window}")
    else:
        print(json.dumps(point.model_dump(mode="json"), indent=2))
    await db.dispose_engine()
    return 0


def cmd_export_lexicon(args: argparse.Namespace) -> int:
    from adanos.sentiment.lexicon import export_lexicon

    count = export_lexicon(args.out)
    print(f"wrote {count} lexicon terms to {args.out}")
    return 0


async def cmd_queue(args: argparse.Namespace) -> int:
    """Queue depth and lag, for checking whether the worker is keeping up."""
    from adanos.bus.streams import RawStreamConsumer

    consumer = RawStreamConsumer("cli-probe")
    await consumer.ensure_group()
    print(json.dumps(await consumer.depth(), indent=2))
    await consumer.close()
    return 0


# ----------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adanos",
        description="Sentiment pipeline: ingest, resolve, score, aggregate, serve.",
    )
    parser.add_argument("--version", action="version", version=f"adanos {__version__}")
    parser.add_argument("--log-level", default=None, help="Override the configured log level.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("migrate", help="Create or update the database schema.")
    p.add_argument("--sql-dir", default="sql")
    p.set_defaults(func=cmd_migrate, is_async=True)

    p = sub.add_parser("load-tickers", help="Load the ticker universe into Postgres.")
    p.add_argument("--file", default=None, help="CSV path; defaults to the configured one.")
    p.set_defaults(func=cmd_load_tickers, is_async=True)

    p = sub.add_parser("collect", help="Run the collectors.")
    p.add_argument(
        "--source",
        action="append",
        choices=["reddit", "x", "news", "polymarket"],
        help="Run only this source; repeatable.",
    )
    p.add_argument("--once", action="store_true", help="One poll per channel, then exit.")
    p.set_defaults(func=cmd_collect, is_async=True)

    p = sub.add_parser("backfill", help="Walk a source backwards through history.")
    p.add_argument("source", choices=["reddit", "x", "news", "polymarket"])
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--channel", default=None, help="One subreddit / feed / tag.")
    p.add_argument("--max-pages", type=int, default=1000)
    p.set_defaults(func=cmd_backfill, is_async=True)

    p = sub.add_parser("work", help="Resolve, score and store from the queue.")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-rollup", action="store_true", help="Do not run the rollup job here.")
    p.set_defaults(func=cmd_work, is_async=True)

    p = sub.add_parser("rollup", help="Aggregate mentions into the signals table.")
    p.add_argument("--loop", action="store_true", help="Keep rolling up on an interval.")
    p.set_defaults(func=cmd_rollup, is_async=True)

    p = sub.add_parser("serve", help="Run the API.")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve, is_async=False)

    p = sub.add_parser("resolve", help="Match one piece of text to tickers.")
    p.add_argument("text")
    p.add_argument("--source", default="reddit", choices=["reddit", "x", "news", "polymarket"])
    p.add_argument("--kind", default="submission")
    p.add_argument("--channel", default="wallstreetbets")
    p.add_argument("--explain", action="store_true", help="Show rejected candidates too.")
    p.set_defaults(func=cmd_resolve, is_async=False)

    p = sub.add_parser("score", help="Score one piece of text.")
    p.add_argument("text")
    p.add_argument("--source", default="reddit", choices=["reddit", "x", "news", "polymarket"])
    p.add_argument("--kind", default="submission")
    p.add_argument("--dry-run", action="store_true", help="Accepted for symmetry; scoring is local.")
    p.set_defaults(func=cmd_score, is_async=False)

    p = sub.add_parser("signal", help="Read the aggregated signal for a ticker.")
    p.add_argument("ticker")
    p.add_argument("--window", default="1h")
    p.set_defaults(func=cmd_signal, is_async=True)

    p = sub.add_parser("export-lexicon", help="Write the finance lexicon out as JSON.")
    p.add_argument("--out", default="data/finance_lexicon.json")
    p.set_defaults(func=cmd_export_lexicon, is_async=False)

    p = sub.add_parser("queue", help="Show queue depth and consumer lag.")
    p.set_defaults(func=cmd_queue, is_async=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level)

    try:
        if args.is_async:
            return asyncio.run(args.func(args))
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
