"""Finding candidate tickers in text.

Three passes, in descending order of trust:

1. **Cashtags** - `$AAPL`. Unambiguous by construction: someone typed a dollar
   sign in front of a symbol. Matched with a regex.
2. **Company names** - "Apple", "Nvidia", "Beyond Meat". Matched with an
   Aho-Corasick automaton, which finds every name in the universe in a single
   pass over the text regardless of how many thousands of names there are. A
   trie scan is O(len(text)); looping the dictionary would be O(len(text) x names).
3. **Bare symbols** - `AAPL` with no dollar sign. Cheap to find and frequently
   right on finance forums, but also how you get "IT", "ALL" and "ON". Only
   emitted for symbols that pass the length and ambiguity rules.

This module only produces *candidates*. Deciding whether a candidate is really
the company is the job of `context.py`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from adanos.logging_setup import get_logger
from adanos.resolution.universe import TickerUniverse
from adanos.schemas import MatchMethod

log = get_logger(__name__)

# $AAPL, $BRK.B. Upper-case only: "$apple" is a price, not a cashtag.
CASHTAG_RE = re.compile(r"\$([A-Z]{1,6}(?:[.\-][A-Z]{1,2})?)\b")

# A bare upper-case token that could be a symbol.
BARE_TICKER_RE = re.compile(r"\b([A-Z]{2,5})\b")

# Characters that may sit either side of a name match. A name flanked by letters
# or digits is part of a longer word ("Snapchat" is not "Snap").
_WORD_CHARS = re.compile(r"[A-Za-z0-9]")


@dataclass(slots=True)
class Candidate:
    """A possible ticker mention, before the context check."""

    ticker: str
    method: MatchMethod
    span_start: int
    span_end: int
    matched_text: str
    # Name matched on a surface form, for logging which alias fired.
    surface: str | None = None

    @property
    def span(self) -> tuple[int, int]:
        return (self.span_start, self.span_end)


class TickerExtractor:
    """Extracts ticker candidates from text.

    Build once at worker start; the automaton is immutable and shared across
    every document the worker scores.
    """

    def __init__(
        self,
        universe: TickerUniverse,
        min_name_length: int = 4,
        enable_bare_tickers: bool = True,
    ) -> None:
        self._universe = universe
        self._min_name_length = min_name_length
        self._enable_bare = enable_bare_tickers
        self._automaton = self._build_automaton()

    def _build_automaton(self) -> object | None:
        """Compile the company-name trie.

        Short names are excluded: a 3-letter name produces far more false hits
        than real ones, and those companies are nearly always written as cashtags.
        """
        try:
            import ahocorasick
        except ImportError:
            log.warning("extractor.no_ahocorasick", fallback="name matching disabled")
            return None

        automaton = ahocorasick.Automaton()
        added = 0
        for surface, ticker in self._universe.name_map().items():
            if len(surface) < self._min_name_length:
                continue
            # Value is (surface, ticker) so the match can report which alias hit.
            automaton.add_word(surface, (surface, ticker))
            added += 1

        if added == 0:
            log.warning("extractor.empty_automaton")
            return None
        automaton.make_automaton()
        log.info("extractor.automaton_built", names=added)
        return automaton

    # ----------------------------------------------------------------- matching

    def extract(self, text: str, known_cashtags: list[str] | None = None) -> list[Candidate]:
        """All candidates in `text`, de-overlapped and deduplicated.

        `known_cashtags` lets a source hand over symbols it already parsed (X
        supplies these in `entities.cashtags`), which are trusted outright.
        """
        if not text:
            return []

        candidates: list[Candidate] = []
        candidates.extend(self._extract_cashtags(text))
        candidates.extend(self._extract_names(text))
        if self._enable_bare:
            candidates.extend(self._extract_bare(text))

        if known_cashtags:
            candidates.extend(self._from_known_cashtags(text, known_cashtags))

        return self._resolve_overlaps(candidates)

    def _extract_cashtags(self, text: str) -> list[Candidate]:
        out: list[Candidate] = []
        for match in CASHTAG_RE.finditer(text):
            symbol = match.group(1).upper()
            if symbol not in self._universe:
                continue
            out.append(
                Candidate(
                    ticker=symbol,
                    method=MatchMethod.CASHTAG,
                    span_start=match.start(),
                    span_end=match.end(),
                    matched_text=match.group(0),
                )
            )
        return out

    def _extract_names(self, text: str) -> list[Candidate]:
        """Scan for company names with the automaton."""
        if self._automaton is None:
            return []

        lowered = text.lower()
        out: list[Candidate] = []
        # iter() yields (end_index, value) for every dictionary word in the text.
        for end_index, (surface, ticker) in self._automaton.iter(lowered):  # type: ignore[union-attr]
            start = end_index - len(surface) + 1
            end = end_index + 1
            if not self._is_whole_word(text, start, end):
                continue
            out.append(
                Candidate(
                    ticker=ticker,
                    method=MatchMethod.COMPANY_NAME,
                    span_start=start,
                    span_end=end,
                    matched_text=text[start:end],
                    surface=surface,
                )
            )
        return out

    def _extract_bare(self, text: str) -> list[Candidate]:
        """Upper-case tokens that are symbols in the universe.

        Ambiguous symbols are still emitted here; the context check is what
        decides them. Emitting nothing would lose every "NVDA earnings tomorrow"
        post that omits the dollar sign, which on Reddit is most of them.
        """
        out: list[Candidate] = []
        for match in BARE_TICKER_RE.finditer(text):
            symbol = match.group(1)
            entry = self._universe.get(symbol)
            if entry is None:
                continue
            # A cashtag at this position was already captured with higher trust.
            if match.start() > 0 and text[match.start() - 1] == "$":
                continue
            out.append(
                Candidate(
                    ticker=symbol,
                    method=MatchMethod.BARE_TICKER,
                    span_start=match.start(),
                    span_end=match.end(),
                    matched_text=symbol,
                )
            )
        return out

    def _from_known_cashtags(self, text: str, cashtags: list[str]) -> list[Candidate]:
        """Candidates from symbols the source already parsed for us."""
        out: list[Candidate] = []
        for raw in cashtags:
            symbol = raw.upper().lstrip("$")
            if symbol not in self._universe:
                continue
            # Locate it for the span; fall back to 0 if the text was truncated.
            position = text.upper().find(f"${symbol}")
            start = position if position >= 0 else 0
            out.append(
                Candidate(
                    ticker=symbol,
                    method=MatchMethod.CASHTAG,
                    span_start=start,
                    span_end=start + len(symbol) + 1,
                    matched_text=f"${symbol}",
                )
            )
        return out

    @staticmethod
    def _is_whole_word(text: str, start: int, end: int) -> bool:
        """Reject a name that is a fragment of a longer word."""
        before = text[start - 1] if start > 0 else " "
        after = text[end] if end < len(text) else " "
        if _WORD_CHARS.match(before) or _WORD_CHARS.match(after):
            return False
        # "Apple's" is fine; the apostrophe is handled by the check above
        # because the match ends before it.
        return True

    @staticmethod
    def _resolve_overlaps(candidates: list[Candidate]) -> list[Candidate]:
        """Keep the strongest, longest candidate per span, one per ticker.

        Two things are happening here. Overlapping spans are resolved in favour
        of the longer, more trusted match, so "Beyond Meat" wins over "Beyond".
        Then repeated mentions of one ticker collapse to its best occurrence,
        since a post naming Nvidia five times is still one mention of Nvidia.
        """
        if not candidates:
            return []

        trust = {
            MatchMethod.CASHTAG: 3,
            MatchMethod.MARKET_METADATA: 3,
            MatchMethod.COMPANY_NAME: 2,
            MatchMethod.BARE_TICKER: 1,
        }

        # Longest span first, then most trusted, so the winner is picked first.
        ordered = sorted(
            candidates,
            key=lambda c: (-(c.span_end - c.span_start), -trust[c.method], c.span_start),
        )

        taken: list[tuple[int, int]] = []
        kept: dict[str, Candidate] = {}

        for cand in ordered:
            if any(cand.span_start < t_end and cand.span_end > t_start for t_start, t_end in taken):
                continue
            taken.append((cand.span_start, cand.span_end))
            existing = kept.get(cand.ticker)
            if existing is None or trust[cand.method] > trust[existing.method]:
                kept[cand.ticker] = cand

        return sorted(kept.values(), key=lambda c: c.span_start)
