"""Persisting raw documents and scored mentions.

Both writes are bulk upserts. The worker hands over a batch, not a row, because
one round trip per mention would make the database the bottleneck long before
the models were.

Raw documents are stored alongside mentions so a model change can be replayed
against history without re-reading the source APIs — which for X and Reddit is
not merely slow but impossible past their retention windows.
"""

from __future__ import annotations

from adanos import db
from adanos.logging_setup import get_logger
from adanos.schemas import RawDocument, ScoredMention

log = get_logger(__name__)

_RAW_UPSERT = """
INSERT INTO raw_documents
    (source, source_id, kind, created_at, fetched_at, channel, author,
     title, body, url, lang, content_hash, engagement, meta)
VALUES
    (:source, :source_id, :kind, :created_at, :fetched_at, :channel, :author,
     :title, :body, :url, :lang, :content_hash,
     CAST(:engagement AS jsonb), CAST(:meta AS jsonb))
ON CONFLICT (source, source_id, created_at) DO UPDATE SET
    -- Engagement keeps climbing after a post is first seen; the rest is fixed.
    engagement = EXCLUDED.engagement,
    fetched_at = EXCLUDED.fetched_at
"""

_MENTION_UPSERT = """
INSERT INTO mentions
    (created_at, scored_at, ticker, source, kind, source_id, channel, author, url,
     match_method, match_confidence, context_score,
     sentiment, sentiment_label, model_name, components,
     engagement, weight, content_hash, text_excerpt)
VALUES
    (:created_at, now(), :ticker, :source, :kind, :source_id, :channel, :author, :url,
     :match_method, :match_confidence, :context_score,
     :sentiment, :sentiment_label, :model_name, CAST(:components AS jsonb),
     CAST(:engagement AS jsonb), :weight, :content_hash, :text_excerpt)
ON CONFLICT (source, source_id, ticker, created_at) DO UPDATE SET
    -- A re-score (new model, re-run backfill) replaces the old numbers.
    sentiment        = EXCLUDED.sentiment,
    sentiment_label  = EXCLUDED.sentiment_label,
    model_name       = EXCLUDED.model_name,
    components       = EXCLUDED.components,
    match_confidence = EXCLUDED.match_confidence,
    context_score    = EXCLUDED.context_score,
    engagement       = EXCLUDED.engagement,
    weight           = EXCLUDED.weight,
    scored_at        = now()
"""

# Enough text to audit a decision, not enough to double the table's size.
_EXCERPT_LENGTH = 500


class MentionWriter:
    """Bulk writer for raw documents and scored mentions."""

    def __init__(self) -> None:
        self.documents_written = 0
        self.mentions_written = 0

    async def write_documents(self, docs: list[RawDocument]) -> int:
        if not docs:
            return 0
        params = [
            {
                "source": doc.source.value,
                "source_id": doc.source_id,
                "kind": doc.kind.value,
                "created_at": doc.created_at,
                "fetched_at": doc.fetched_at,
                "channel": doc.channel,
                "author": doc.author,
                "title": doc.title,
                "body": doc.text,
                "url": doc.url,
                "lang": doc.lang,
                "content_hash": doc.content_hash(),
                "engagement": db.jsonb(doc.engagement.model_dump(exclude_none=True)),
                "meta": db.jsonb(doc.meta),
            }
            for doc in docs
        ]
        await db.execute(_RAW_UPSERT, params)
        self.documents_written += len(params)
        return len(params)

    async def write_mentions(self, mentions: list[ScoredMention]) -> int:
        if not mentions:
            return 0
        params = [
            {
                "created_at": m.created_at,
                "ticker": m.ticker,
                "source": m.source.value,
                "kind": m.kind.value,
                "source_id": m.source_id,
                "channel": m.channel,
                "author": m.author,
                "url": m.url,
                "match_method": m.match_method.value,
                "match_confidence": m.match_confidence,
                "context_score": m.context_score,
                "sentiment": m.sentiment.compound,
                "sentiment_label": m.sentiment.label,
                "model_name": m.sentiment.model_name,
                "components": db.jsonb(m.sentiment.components),
                "engagement": db.jsonb(m.engagement.model_dump(exclude_none=True)),
                "weight": m.weight,
                "content_hash": m.content_hash,
                "text_excerpt": m.text[:_EXCERPT_LENGTH],
            }
            for m in mentions
        ]
        await db.execute(_MENTION_UPSERT, params)
        self.mentions_written += len(params)
        log.debug("writer.mentions_written", count=len(params))
        return len(params)

    def stats(self) -> dict[str, int]:
        return {
            "documents_written": self.documents_written,
            "mentions_written": self.mentions_written,
        }
