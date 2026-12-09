"""The ticker universe: the only symbols the resolver is allowed to produce.

A universe entry carries more than a symbol and a name. It also carries:

  * `aliases`      - the other ways people write it ("Googl", "Alphabet", "Meta",
                     "Facebook", "FB"). Brand names matter more than legal names;
                     nobody posts about "Alphabet Inc. Class A".
  * `is_ambiguous` - the name or symbol is also an ordinary English word, a
                     common abbreviation, or slang. These never match on name
                     alone; they need a cashtag or a passing context check.
  * `context_terms`- words that pin the company specifically ("iphone", "tim cook"
                     for AAPL). These add weight during disambiguation.

Loaded from CSV so the list is operations data, not code, and can be refreshed
from an exchange listing without a deploy.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from adanos.logging_setup import get_logger

log = get_logger(__name__)

# Symbols that collide with everyday words or common abbreviations. A bare
# "ALL" or "IT" or "ON" in a sentence is almost never the ticker, so these are
# forced through the context check even when written as a cashtag-less token.
AMBIGUOUS_SYMBOLS = frozenset(
    {
        "A", "ALL", "AN", "ANY", "ARE", "AT", "BE", "BIG", "BY", "CAN", "CAR",
        "CARS", "CEO", "COST", "DD", "DO", "EAT", "EDIT", "EOD", "EV", "EYE",
        "FAST", "FOR", "FUN", "GO", "GOOD", "GPS", "HAS", "HE", "HOPE", "HUGE",
        "IT", "KEY", "LOVE", "LOW", "MAN", "ME", "NEW", "NEXT", "NICE", "NOW",
        "ON", "ONE", "OPEN", "OR", "OUT", "PLAY", "POST", "PUMP", "REAL", "RIDE",
        "RUN", "SAFE", "SEE", "SO", "STAY", "TEAM", "TELL", "THE", "TRUE", "TRY",
        "TURN", "UP", "US", "USA", "VERY", "WELL", "WISH", "WORK", "YOU", "FREE",
        "GAIN", "GAINS", "HUT", "LIFE", "MOON", "PRO", "RARE", "RICK", "SELF",
        "TACO", "WOOF", "YOLO", "CALL", "CALLS", "PUT", "PUTS", "HOLD", "BUY",
        "SELL", "RIP", "ATH", "IPO", "ETF", "FD", "FDS", "YTD", "EPS", "PE",
    }
)

# Company names that are also ordinary nouns. The "Apple the fruit" problem.
AMBIGUOUS_NAMES = frozenset(
    {
        # Ordinary nouns and verbs that are also company names. The test for
        # membership here is "would a reader meet this word in a sentence that
        # has nothing to do with markets" - which is why "Apple" and "Gap" are
        # listed and "Nvidia" and "Palantir" are not: a distinctive coined name
        # needs no disambiguation and flagging it only loses real mentions.
        "apple", "amazon", "gap", "target", "visa", "shell", "ford", "block",
        "match", "square", "unity", "lucid", "oracle", "sun", "delta",
        "alliance", "general", "national", "american", "first", "united",
        "capital", "progressive", "liberty", "boston", "carnival", "dollar",
        "frontier", "guess", "hope", "host", "jack", "limelight", "marathon",
        "olympic", "pioneer", "premier", "range", "sage", "signet", "sprout",
        "summit", "vice", "vital", "wave", "wolf", "yelp", "zoom", "crocs",
        "chewy", "peloton", "snap", "arm", "core", "now", "open", "key",
        "nordic", "monster", "strategy", "team", "cost", "play", "real",
        # Names that are also well-known people or places.
        "tesla", "berkshire", "nike",
    }
)


@dataclass(slots=True)
class TickerEntry:
    ticker: str
    name: str
    exchange: str = ""
    sector: str = ""
    aliases: list[str] = field(default_factory=list)
    is_ambiguous: bool = False
    context_terms: list[str] = field(default_factory=list)
    active: bool = True

    def all_names(self) -> list[str]:
        """Every surface form that should be looked for in text."""
        forms = [self.name, *self.aliases]
        # Legal suffixes are noise for matching: "Tesla, Inc." is written "Tesla".
        trimmed = [strip_corporate_suffix(f) for f in forms]
        seen: dict[str, None] = {}
        for form in [*forms, *trimmed]:
            cleaned = form.strip()
            if len(cleaned) >= 2:
                seen.setdefault(cleaned, None)
        return list(seen)


_SUFFIXES = (
    " inc.", " inc", " incorporated", " corporation", " corp.", " corp",
    " company", " co.", " plc", " ltd.", " ltd", " limited", " holdings",
    " holding", " group", " n.v.", " nv", " s.a.", " sa", " ag", " class a",
    " class b", " class c", " & co.", " technologies", " technology",
    " international", " industries", " enterprises", " systems",
)


def strip_corporate_suffix(name: str) -> str:
    """Drop one trailing legal suffix. 'Apple Inc.' -> 'Apple'."""
    low = name.lower().rstrip(" .,")
    for suffix in _SUFFIXES:
        if low.endswith(suffix):
            return name[: len(low) - len(suffix)].strip(" .,")
    return name.strip(" .,")


class TickerUniverse:
    """Indexed access to the ticker list."""

    def __init__(self, entries: list[TickerEntry]) -> None:
        self._by_ticker: dict[str, TickerEntry] = {}
        # Lowercased surface form -> ticker. Several names can map to one ticker.
        self._by_name: dict[str, str] = {}

        for entry in entries:
            if not entry.active:
                continue
            symbol = entry.ticker.upper().strip()
            if not symbol:
                continue
            entry.ticker = symbol
            # Mark ambiguity from the curated lists as well as the CSV column,
            # so a fresh exchange dump is safe to load without hand-editing.
            if symbol in AMBIGUOUS_SYMBOLS:
                entry.is_ambiguous = True
            self._by_ticker[symbol] = entry

            for form in entry.all_names():
                key = form.lower()
                if key in AMBIGUOUS_NAMES:
                    entry.is_ambiguous = True
                # A name already claimed by another ticker is ambiguous for both.
                if key in self._by_name and self._by_name[key] != symbol:
                    other = self._by_ticker.get(self._by_name[key])
                    if other is not None:
                        other.is_ambiguous = True
                    entry.is_ambiguous = True
                    continue
                self._by_name[key] = symbol

        log.info(
            "universe.loaded",
            tickers=len(self._by_ticker),
            names=len(self._by_name),
            ambiguous=sum(1 for e in self._by_ticker.values() if e.is_ambiguous),
        )

    # ------------------------------------------------------------------ lookups

    def __len__(self) -> int:
        return len(self._by_ticker)

    def __contains__(self, ticker: str) -> bool:
        return ticker.upper() in self._by_ticker

    def get(self, ticker: str) -> TickerEntry | None:
        return self._by_ticker.get(ticker.upper())

    def by_name(self, name: str) -> TickerEntry | None:
        symbol = self._by_name.get(name.lower().strip())
        return self._by_ticker.get(symbol) if symbol else None

    def tickers(self) -> list[str]:
        return sorted(self._by_ticker)

    def entries(self) -> list[TickerEntry]:
        return list(self._by_ticker.values())

    def name_map(self) -> dict[str, str]:
        """Lowercased surface form -> ticker, for building the matcher automaton."""
        return dict(self._by_name)

    def is_ambiguous(self, ticker: str) -> bool:
        entry = self.get(ticker)
        return bool(entry and entry.is_ambiguous)

    def context_terms(self, ticker: str) -> list[str]:
        entry = self.get(ticker)
        return list(entry.context_terms) if entry else []

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, path: str | Path) -> TickerUniverse:
        """Load from CSV. Falls back to a small built-in list when absent."""
        file = Path(path)
        if not file.exists():
            log.warning("universe.file_missing", path=str(file), fallback="builtin")
            return cls(_builtin_entries())
        return cls(cls.parse_csv(file))

    @staticmethod
    def parse_csv(path: Path) -> list[TickerEntry]:
        """Read ticker,name,exchange,sector,aliases,is_ambiguous,context_terms.

        `aliases` and `context_terms` are pipe-separated so the file stays
        editable in a spreadsheet.
        """
        entries: list[TickerEntry] = []
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ticker = (row.get("ticker") or "").strip().upper()
                name = (row.get("name") or "").strip()
                if not ticker or not name:
                    continue
                entries.append(
                    TickerEntry(
                        ticker=ticker,
                        name=name,
                        exchange=(row.get("exchange") or "").strip(),
                        sector=(row.get("sector") or "").strip(),
                        aliases=_split_list(row.get("aliases")),
                        is_ambiguous=_as_bool(row.get("is_ambiguous")),
                        context_terms=_split_list(row.get("context_terms")),
                        active=_as_bool(row.get("active"), default=True),
                    )
                )
        return entries

    @classmethod
    async def load_from_db(cls) -> TickerUniverse:
        """Load from the `tickers` table, which is the source of truth in prod."""
        from adanos import db

        rows = await db.fetch_all(
            """
            SELECT ticker, name, exchange, sector, aliases, is_ambiguous,
                   context_terms, active
            FROM tickers WHERE active = TRUE
            """
        )
        entries = [
            TickerEntry(
                ticker=row["ticker"],
                name=row["name"],
                exchange=row["exchange"] or "",
                sector=row["sector"] or "",
                aliases=list(row["aliases"] or []),
                is_ambiguous=bool(row["is_ambiguous"]),
                context_terms=list(row["context_terms"] or []),
                active=bool(row["active"]),
            )
            for row in rows
        ]
        return cls(entries)

    async def sync_to_db(self) -> int:
        """Push the file-loaded universe into Postgres."""
        from adanos import db

        params = [
            {
                "ticker": e.ticker,
                "name": e.name,
                "exchange": e.exchange or None,
                "sector": e.sector or None,
                "aliases": e.aliases,
                "is_ambiguous": e.is_ambiguous,
                "context_terms": e.context_terms,
            }
            for e in self.entries()
        ]
        if not params:
            return 0
        await db.execute(
            """
            INSERT INTO tickers
                (ticker, name, exchange, sector, aliases, is_ambiguous, context_terms, updated_at)
            VALUES
                (:ticker, :name, :exchange, :sector, :aliases, :is_ambiguous, :context_terms, now())
            ON CONFLICT (ticker) DO UPDATE SET
                name = EXCLUDED.name,
                exchange = EXCLUDED.exchange,
                sector = EXCLUDED.sector,
                aliases = EXCLUDED.aliases,
                is_ambiguous = EXCLUDED.is_ambiguous,
                context_terms = EXCLUDED.context_terms,
                active = TRUE,
                updated_at = now()
            """,
            params,
        )
        log.info("universe.synced_to_db", tickers=len(params))
        return len(params)


def _split_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.replace(";", "|").split("|") if part.strip()]


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "y", "t")


def _builtin_entries() -> list[TickerEntry]:
    """A minimal universe so the pipeline runs before the CSV is provisioned."""
    seed = [
        ("AAPL", "Apple", ["Apple Inc"], ["iphone", "ipad", "mac", "tim cook", "app store"]),
        ("MSFT", "Microsoft", ["MSFT"], ["azure", "windows", "satya nadella", "office"]),
        ("NVDA", "Nvidia", ["NVDA"], ["gpu", "h100", "jensen huang", "cuda", "blackwell"]),
        ("TSLA", "Tesla", ["TSLA"], ["elon musk", "model 3", "cybertruck", "gigafactory"]),
        ("AMZN", "Amazon", ["Amazon.com"], ["aws", "prime", "bezos", "jassy"]),
        ("GOOGL", "Alphabet", ["Google", "GOOG"], ["search", "youtube", "android", "pichai"]),
        ("META", "Meta Platforms", ["Facebook", "Instagram"], ["zuckerberg", "whatsapp", "reality labs"]),
        ("GME", "GameStop", ["GME"], ["ryan cohen", "short squeeze", "console"]),
        ("AMC", "AMC Entertainment", ["AMC"], ["theaters", "box office", "adam aron"]),
        ("SPY", "SPDR S&P 500 ETF", ["SPY"], ["index", "etf", "s&p"]),
    ]
    return [
        TickerEntry(ticker=t, name=n, aliases=a, context_terms=c, exchange="NASDAQ")
        for t, n, a, c in seed
    ]
