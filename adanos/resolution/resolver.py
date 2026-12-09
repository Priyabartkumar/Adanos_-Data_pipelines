"""Stage 2 entry point: a document in, accepted ticker matches out.

The resolver runs the extractor, puts every candidate through the context check,
and returns only the matches that survived — plus, for observability, the ones
that did not and why. Match-rate and rejection-reason counters live here because
this is the stage whose quality is hardest to eyeball and easiest to regress.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from adanos.config import ResolutionConfig, get_settings
from adanos.logging_setup import get_logger
from adanos.resolution.context import ContextChecker
from adanos.resolution.extractor import Candidate, TickerExtractor
from adanos.resolution.universe import TickerUniverse
from adanos.schemas import DocKind, MatchMethod, RawDocument, Source, TickerMatch

log = get_logger(__name__)


@dataclass(slots=True)
class ResolutionStats:
    documents: int = 0
    candidates: int = 0
    accepted: int = 0
    rejected: int = 0
    documents_with_match: int = 0
    by_method: Counter[str] = field(default_factory=Counter)
    reject_reasons: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, object]:
        return {
            "documents": self.documents,
            "candidates": self.candidates,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "match_rate": round(self.documents_with_match / self.documents, 4)
            if self.documents
            else 0.0,
            "accept_rate": round(self.accepted / self.candidates, 4) if self.candidates else 0.0,
            "by_method": dict(self.by_method),
            "top_reject_reasons": dict(self.reject_reasons.most_common(6)),
        }


class TickerResolver:
    """Matches documents to tickers and checks the context of each match."""

    def __init__(
        self,
        universe: TickerUniverse | None = None,
        cfg: ResolutionConfig | None = None,
    ) -> None:
        settings = get_settings()
        self._cfg = cfg or settings.resolution
        self._universe = universe or TickerUniverse.load(self._cfg.universe_file)
        self._extractor = TickerExtractor(
            self._universe,
            min_name_length=self._cfg.min_name_length,
        )
        self._context = ContextChecker(self._cfg, self._universe)
        self.stats = ResolutionStats()

    @property
    def universe(self) -> TickerUniverse:
        return self._universe

    # ------------------------------------------------------------------- public

    def resolve(self, doc: RawDocument, keep_rejected: bool = False) -> list[TickerMatch]:
        """Accepted matches for a document, best first.

        With `keep_rejected`, the rejected candidates are returned too, flagged
        and annotated. That is how the match-quality review script samples
        decisions without re-running the whole pipeline.
        """
        text = doc.full_text()
        self.stats.documents += 1

        candidates = self._candidates(doc, text)
        self.stats.candidates += len(candidates)

        accepted: list[TickerMatch] = []
        rejected: list[TickerMatch] = []

        for candidate in candidates:
            verdict = self._context.check(
                candidate,
                text,
                source=doc.source,
                kind=doc.kind,
                channel=doc.channel,
            )
            match = TickerMatch(
                ticker=candidate.ticker,
                name=self._name_of(candidate.ticker),
                method=candidate.method,
                span_start=candidate.span_start,
                span_end=candidate.span_end,
                matched_text=candidate.matched_text,
                confidence=verdict.confidence,
                context_score=verdict.score,
                context_keywords=verdict.keywords,
                rejected=not verdict.accepted,
                reject_reason=None if verdict.accepted else verdict.reason,
            )
            if verdict.accepted:
                accepted.append(match)
                self.stats.accepted += 1
                self.stats.by_method[candidate.method.value] += 1
            else:
                rejected.append(match)
                self.stats.rejected += 1
                self.stats.reject_reasons[verdict.reason] += 1

        if accepted:
            self.stats.documents_with_match += 1

        # A post listing thirty tickers is a watchlist dump, not an opinion about
        # any one of them. Keep the best few and drop the tail.
        accepted.sort(key=lambda m: (-m.confidence, -m.context_score, m.span_start))
        accepted = accepted[: self._cfg.max_mentions_per_doc]

        return [*accepted, *rejected] if keep_rejected else accepted

    def resolve_batch(self, docs: list[RawDocument]) -> list[tuple[RawDocument, list[TickerMatch]]]:
        """Resolve many documents, keeping only those with at least one match."""
        out: list[tuple[RawDocument, list[TickerMatch]]] = []
        for doc in docs:
            matches = self.resolve(doc)
            if matches:
                out.append((doc, matches))
        return out

    # ------------------------------------------------------------------ private

    def _candidates(self, doc: RawDocument, text: str) -> list[Candidate]:
        """Extractor candidates, plus any the source resolved for us."""
        known = doc.meta.get("cashtags") if doc.source is Source.X else None
        candidates = self._extractor.extract(
            text,
            known_cashtags=list(known) if isinstance(known, list) else None,
        )

        # Polymarket markets sometimes name the asset in metadata rather than in
        # a form the text matcher would catch. Those are pre-resolved.
        if doc.source is Source.POLYMARKET and doc.kind is DocKind.MARKET:
            candidates.extend(self._market_candidates(doc, text, candidates))

        return candidates

    def _market_candidates(
        self, doc: RawDocument, text: str, existing: list[Candidate]
    ) -> list[Candidate]:
        """Tickers named in a market's metadata, as trusted candidates."""
        found = {c.ticker for c in existing}
        out: list[Candidate] = []
        raw = doc.meta.get("tickers")
        if not isinstance(raw, list):
            return out
        for item in raw:
            symbol = str(item).upper().lstrip("$")
            if symbol in found or symbol not in self._universe:
                continue
            out.append(
                Candidate(
                    ticker=symbol,
                    method=MatchMethod.MARKET_METADATA,
                    span_start=0,
                    span_end=min(len(text), 1),
                    matched_text=symbol,
                )
            )
        return out

    def _name_of(self, ticker: str) -> str | None:
        entry = self._universe.get(ticker)
        return entry.name if entry else None

    def log_stats(self) -> None:
        log.info("resolver.stats", **self.stats.as_dict())
