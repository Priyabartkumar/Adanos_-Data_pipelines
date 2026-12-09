-- Adanos pipeline schema. PostgreSQL 14+; TimescaleDB used when available.
-- Safe to run repeatedly.

CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ---------------------------------------------------------------------------
-- Ticker universe: the only names the resolver will ever match.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tickers (
    ticker          TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    exchange        TEXT,
    sector          TEXT,
    -- Alternate names/brands ("Google", "Alphabet", "GOOG") used by the matcher.
    aliases         TEXT[] NOT NULL DEFAULT '{}',
    -- Words that are also plain English ("Apple", "Gap"): need a context check.
    is_ambiguous    BOOLEAN NOT NULL DEFAULT FALSE,
    -- Terms that strongly indicate the company rather than the common noun.
    context_terms   TEXT[] NOT NULL DEFAULT '{}',
    active          BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- Collector cursors: where each source left off, so backfills are clean.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS collector_cursors (
    source          TEXT NOT NULL,
    -- Subreddit, feed url, cashtag batch, or market tag.
    channel         TEXT NOT NULL DEFAULT '',
    -- Opaque pagination token from the source (reddit `after`, X `since_id`).
    cursor          TEXT,
    -- Newest content timestamp we have already published.
    last_seen_at    TIMESTAMPTZ,
    -- Oldest point reached while walking backwards; NULL until a backfill starts.
    backfill_until  TIMESTAMPTZ,
    backfill_done   BOOLEAN NOT NULL DEFAULT FALSE,
    items_seen      BIGINT NOT NULL DEFAULT 0,
    last_error      TEXT,
    last_run_at     TIMESTAMPTZ,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (source, channel)
);

-- ---------------------------------------------------------------------------
-- Raw documents. Kept so scoring can be replayed after a model change
-- without re-hitting the source APIs.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS raw_documents (
    source          TEXT NOT NULL,
    source_id       TEXT NOT NULL,
    kind            TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL,
    fetched_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    channel         TEXT,
    author          TEXT,
    title           TEXT,
    body            TEXT NOT NULL,
    url             TEXT,
    lang            TEXT,
    content_hash    TEXT,
    engagement      JSONB NOT NULL DEFAULT '{}'::jsonb,
    meta            JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (source, source_id, created_at)
);

SELECT create_hypertable('raw_documents', 'created_at',
                         chunk_time_interval => INTERVAL '1 day',
                         if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS raw_documents_hash_idx
    ON raw_documents (content_hash, created_at DESC);
CREATE INDEX IF NOT EXISTS raw_documents_channel_idx
    ON raw_documents (source, channel, created_at DESC);

-- ---------------------------------------------------------------------------
-- Scored mentions: one row per (document, ticker). The atomic fact table.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS mentions (
    id               BIGSERIAL,
    created_at       TIMESTAMPTZ NOT NULL,
    scored_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    ticker           TEXT NOT NULL,
    source           TEXT NOT NULL,
    kind             TEXT NOT NULL,
    source_id        TEXT NOT NULL,
    channel          TEXT,
    author           TEXT,
    url              TEXT,

    match_method     TEXT NOT NULL,
    match_confidence REAL NOT NULL,
    context_score    REAL NOT NULL DEFAULT 0,

    sentiment        REAL NOT NULL,
    sentiment_label  TEXT NOT NULL,
    model_name       TEXT NOT NULL,
    components       JSONB NOT NULL DEFAULT '{}'::jsonb,

    engagement       JSONB NOT NULL DEFAULT '{}'::jsonb,
    weight           REAL NOT NULL DEFAULT 1,
    content_hash     TEXT,
    text_excerpt     TEXT,
    PRIMARY KEY (id, created_at),
    -- One row per document per ticker; re-scoring updates in place.
    UNIQUE (source, source_id, ticker, created_at)
);

SELECT create_hypertable('mentions', 'created_at',
                         chunk_time_interval => INTERVAL '1 day',
                         if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS mentions_ticker_time_idx
    ON mentions (ticker, created_at DESC);
CREATE INDEX IF NOT EXISTS mentions_source_time_idx
    ON mentions (source, created_at DESC);
CREATE INDEX IF NOT EXISTS mentions_ticker_source_time_idx
    ON mentions (ticker, source, created_at DESC);

-- ---------------------------------------------------------------------------
-- Aggregated signals, one row per (ticker, bucket, bucket_start).
-- Written by the rollup job; read by the API.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS signals (
    ticker             TEXT NOT NULL,
    bucket             TEXT NOT NULL,
    bucket_start       TIMESTAMPTZ NOT NULL,
    sentiment          REAL NOT NULL,
    raw_sentiment      REAL NOT NULL DEFAULT 0,
    mentions           INTEGER NOT NULL DEFAULT 0,
    weight_sum         REAL NOT NULL DEFAULT 0,
    bullish            INTEGER NOT NULL DEFAULT 0,
    bearish            INTEGER NOT NULL DEFAULT 0,
    neutral            INTEGER NOT NULL DEFAULT 0,
    by_source          JSONB NOT NULL DEFAULT '{}'::jsonb,
    mentions_by_source JSONB NOT NULL DEFAULT '{}'::jsonb,
    concentration      REAL NOT NULL DEFAULT 0,
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, bucket, bucket_start)
);

SELECT create_hypertable('signals', 'bucket_start',
                         chunk_time_interval => INTERVAL '7 days',
                         if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS signals_bucket_time_idx
    ON signals (bucket, bucket_start DESC);

-- ---------------------------------------------------------------------------
-- Continuous aggregate: 5-minute weighted sentiment straight off mentions.
-- Gives the API a fallback path that never waits on the rollup job.
-- ---------------------------------------------------------------------------
CREATE MATERIALIZED VIEW IF NOT EXISTS mentions_5m
WITH (timescaledb.continuous) AS
SELECT
    ticker,
    time_bucket(INTERVAL '5 minutes', created_at) AS bucket_start,
    SUM(sentiment * weight) / NULLIF(SUM(weight), 0) AS sentiment,
    AVG(sentiment)                                  AS raw_sentiment,
    COUNT(*)                                        AS mentions,
    SUM(weight)                                     AS weight_sum,
    COUNT(*) FILTER (WHERE sentiment >  0.05)       AS bullish,
    COUNT(*) FILTER (WHERE sentiment < -0.05)       AS bearish,
    COUNT(*) FILTER (WHERE sentiment BETWEEN -0.05 AND 0.05) AS neutral
FROM mentions
GROUP BY ticker, bucket_start
WITH NO DATA;

SELECT add_continuous_aggregate_policy('mentions_5m',
    start_offset => INTERVAL '3 hours',
    end_offset   => INTERVAL '5 minutes',
    schedule_interval => INTERVAL '5 minutes',
    if_not_exists => TRUE);

-- Retention: raw text is bulky, signals are cheap. Adjust per environment.
SELECT add_retention_policy('raw_documents', INTERVAL '90 days', if_not_exists => TRUE);
SELECT add_retention_policy('mentions', INTERVAL '365 days', if_not_exists => TRUE);
