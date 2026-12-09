"""Polymarket collector: Gamma for markets, CLOB for live prices.

A prediction market is not a post, so the document it produces is shaped a little
differently. The text is the market question plus its description, but the signal
that matters is the *price*: "Will NVDA beat Q4 estimates?" trading at 0.78 is a
bullish statement regardless of how the question is worded.

The implied probability therefore travels in `meta` and the scorer uses it as the
primary signal for this source, with the question text only disambiguating which
direction the probability points.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx

from adanos.bus.streams import RawStreamProducer
from adanos.collectors.base import BaseCollector, FetchPage
from adanos.collectors.cursors import Cursor, CursorStore
from adanos.collectors.retry import TransientSourceError
from adanos.config import PolymarketConfig
from adanos.schemas import DocKind, Engagement, RawDocument, Source

# Question wordings that mean "the outcome is good for the asset". Used to decide
# whether a high probability should read as bullish or bearish.
_BULLISH_PHRASINGS = (
    "beat",
    "exceed",
    "above",
    "rise",
    "increase",
    "reach",
    "hit",
    "gain",
    "outperform",
    "record high",
    "all-time high",
    "approve",
    "win",
    "succeed",
    "up ",
)
_BEARISH_PHRASINGS = (
    "miss",
    "below",
    "fall",
    "drop",
    "decline",
    "decrease",
    "crash",
    "bankrupt",
    "lawsuit",
    "recall",
    "resign",
    "layoff",
    "downgrade",
    "underperform",
    "lose",
    "fail",
    "down ",
    "delist",
    "investigation",
)


class PolymarketCollector(BaseCollector):
    source = Source.POLYMARKET

    def __init__(
        self,
        cfg: PolymarketConfig,
        producer: RawStreamProducer,
        cursors: CursorStore,
    ) -> None:
        super().__init__(
            producer=producer,
            cursors=cursors,
            rate_limit=cfg.rate_limit,
            retry=cfg.retry,
            poll_interval=cfg.poll_interval,
        )
        self._cfg = cfg
        self._client: httpx.AsyncClient | None = None

    def channels(self) -> list[str]:
        """One channel per configured tag, so each keeps its own offset."""
        return list(self._cfg.tags) or [""]

    async def setup(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0),
            headers={"User-Agent": "adanos-pipeline/0.1", "Accept": "application/json"},
        )
        self.log.info("polymarket.ready", tags=self._cfg.tags)

    async def teardown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def fetch_new(self, channel: str, cursor: Cursor) -> FetchPage:
        """Active markets for a tag, newest first."""
        if self._client is None:
            raise TransientSourceError("polymarket client not initialised")

        params: dict[str, Any] = {
            "limit": self._cfg.market_limit,
            "active": "true",
            "closed": "false",
            "order": "startDate",
            "ascending": "false",
        }
        if channel:
            params["tag_slug"] = channel

        payload = await self.get_json(self._client, f"{self._cfg.gamma_url}/markets", params=params)
        markets = _as_market_list(payload)

        docs: list[RawDocument] = []
        for market in markets:
            doc = await self._market_to_doc(market, channel)
            if doc is None:
                continue
            # Prices move constantly, so a market is re-emitted whenever its
            # probability shifts materially rather than only when first seen.
            docs.append(doc)

        return FetchPage(documents=docs, has_more=len(markets) >= self._cfg.market_limit)

    async def _market_to_doc(self, market: dict[str, Any], channel: str) -> RawDocument | None:
        question = (market.get("question") or "").strip()
        if not question:
            return None

        market_id = str(market.get("id") or market.get("conditionId") or "")
        if not market_id:
            return None

        description = (market.get("description") or "").strip()
        outcomes = _parse_json_field(market.get("outcomes"))
        prices = [_as_float(p) for p in _parse_json_field(market.get("outcomePrices"))]

        probability = self._yes_probability(outcomes, prices)
        if probability is None and self._cfg.fetch_prices:
            probability = await self._clob_midpoint(market)

        market_start = _first_time(market, ("startDate", "createdAt", "startDateIso"))
        direction = self._question_direction(question)
        # A market document is a *snapshot* of a price, not a post. Its timestamp
        # is the observation time, so a repricing is a new reading rather than an
        # edit of an old one, and the live cursor never filters it out.
        observed_at = datetime.now(UTC)

        # Re-emit on a material move: the dedupe key carries the rounded price,
        # so a 1pp wobble is suppressed but a real repricing gets scored.
        price_bucket = round(probability, 2) if probability is not None else "na"
        source_id = f"{market_id}:{price_bucket}"

        return RawDocument(
            source=Source.POLYMARKET,
            kind=DocKind.MARKET,
            source_id=source_id,
            title=question,
            text=f"{question}. {description}".strip() if description else question,
            url=f"https://polymarket.com/event/{market.get('slug')}" if market.get("slug") else None,
            created_at=observed_at,
            channel=channel or "all",
            engagement=Engagement(
                volume_usd=_as_float(market.get("volumeNum") or market.get("volume")),
            ),
            meta={
                "market_id": market_id,
                "question": question,
                "market_start": market_start.isoformat() if market_start else None,
                "slug": market.get("slug"),
                "outcomes": outcomes,
                "outcome_prices": prices,
                # The number the scorer actually uses for this source.
                "implied_probability": probability,
                # +1 when "yes" is good for the asset, -1 when it is bad, 0 unclear.
                "question_direction": direction,
                "liquidity": _as_float(market.get("liquidityNum") or market.get("liquidity")),
                "end_date": market.get("endDate"),
                "tags": [t.get("slug") for t in market.get("tags", []) or [] if isinstance(t, dict)],
                "clob_token_ids": _parse_json_field(market.get("clobTokenIds")),
            },
        )

    @staticmethod
    def _yes_probability(outcomes: list[Any], prices: list[float | None]) -> float | None:
        """The price of the 'Yes' outcome, as a 0..1 probability."""
        if not prices:
            return None
        labels = [str(o).strip().lower() for o in outcomes]
        for i, label in enumerate(labels):
            if label in ("yes", "true") and i < len(prices) and prices[i] is not None:
                return max(0.0, min(1.0, prices[i]))
        # Binary market with unlabelled sides: the first price is the long side.
        if len(prices) == 2 and prices[0] is not None:
            return max(0.0, min(1.0, prices[0]))
        return None

    async def _clob_midpoint(self, market: dict[str, Any]) -> float | None:
        """Ask the CLOB for a midpoint when Gamma did not include prices."""
        if self._client is None:
            return None
        token_ids = _parse_json_field(market.get("clobTokenIds"))
        if not token_ids:
            return None
        try:
            payload = await self.get_json(
                self._client,
                f"{self._cfg.clob_url}/midpoint",
                params={"token_id": str(token_ids[0])},
            )
        except Exception as exc:  # noqa: BLE001 - a missing price is not fatal
            self.log.debug("polymarket.midpoint_failed", market=market.get("id"), error=str(exc))
            return None
        if isinstance(payload, dict):
            mid = _as_float(payload.get("mid"))
            if mid is not None:
                return max(0.0, min(1.0, mid))
        return None

    @staticmethod
    def _question_direction(question: str) -> int:
        """Whether 'Yes' on this market is good or bad for the asset.

        Checked by earliest match, because the first clause of a question is what
        sets its polarity: "Will X beat estimates before it falls" is bullish.
        """
        low = question.lower()
        bull = min((low.find(p) for p in _BULLISH_PHRASINGS if p in low), default=-1)
        bear = min((low.find(p) for p in _BEARISH_PHRASINGS if p in low), default=-1)
        if bull < 0 and bear < 0:
            return 0
        if bear < 0:
            return 1
        if bull < 0:
            return -1
        return 1 if bull < bear else -1


# ------------------------------------------------------------------- utilities


def _as_market_list(payload: object) -> list[dict[str, Any]]:
    """Gamma returns a bare list on /markets and an object on some tiers."""
    if isinstance(payload, list):
        return [m for m in payload if isinstance(m, dict)]
    if isinstance(payload, dict):
        for key in ("data", "markets", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return [m for m in value if isinstance(m, dict)]
    raise TransientSourceError("unexpected polymarket response shape")


def _parse_json_field(value: object) -> list[Any]:
    """Gamma ships `outcomes` and `outcomePrices` as JSON-encoded strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            return []
    return []


def _as_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _first_time(market: dict[str, Any], keys: tuple[str, ...]) -> datetime | None:
    for key in keys:
        raw = market.get(key)
        if not raw:
            continue
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            continue
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return None
