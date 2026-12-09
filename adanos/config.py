"""Central configuration. Every stage of the pipeline reads its knobs from here.

Values come from environment variables / a .env file so the same image runs in
dev and prod with no code change. Nested settings use the `__` delimiter, e.g.
`ADANOS_REDDIT__CLIENT_ID=...`.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RateLimitConfig(BaseModel):
    """Token-bucket parameters for one source."""

    rate: float = Field(1.0, gt=0, description="Tokens refilled per second.")
    capacity: float = Field(10.0, gt=0, description="Burst size in tokens.")


class RetryConfig(BaseModel):
    """Exponential-backoff retry parameters."""

    attempts: int = Field(5, ge=1)
    initial_backoff: float = Field(1.0, gt=0, description="Seconds before first retry.")
    max_backoff: float = Field(60.0, gt=0)
    jitter: float = Field(0.25, ge=0, le=1, description="Fraction of backoff randomised.")


class RedditConfig(BaseModel):
    enabled: bool = True
    client_id: str = ""
    client_secret: str = ""
    user_agent: str = "adanos-pipeline/0.1 (by u/adanos)"
    username: str | None = None
    password: str | None = None
    # WallStreetBets plus the long tail. Loaded from file when `subreddit_file` is set.
    subreddits: list[str] = Field(
        default_factory=lambda: [
            "wallstreetbets",
            "stocks",
            "investing",
            "stockmarket",
            "options",
            "pennystocks",
            "securityanalysis",
            "valueinvesting",
            "thetagang",
            "spacs",
        ]
    )
    subreddit_file: str | None = "data/subreddits.txt"
    fetch_comments: bool = True
    comment_limit: int = 200
    submission_limit: int = 100
    poll_interval: float = 30.0
    rate_limit: RateLimitConfig = RateLimitConfig(rate=1.0, capacity=5.0)
    retry: RetryConfig = RetryConfig()

    @field_validator("subreddits")
    @classmethod
    def _lower(cls, v: list[str]) -> list[str]:
        return [s.strip().lstrip("r/").lower() for s in v if s.strip()]


class XConfig(BaseModel):
    enabled: bool = True
    bearer_token: str = ""
    base_url: str = "https://api.twitter.com/2"
    # Recent-search mode polls a cashtag query; stream mode holds a filtered stream open.
    mode: str = Field("search", pattern="^(search|stream)$")
    cashtag_batch_size: int = Field(20, ge=1, le=30, description="Cashtags per OR query.")
    max_results: int = Field(100, ge=10, le=100)
    poll_interval: float = 60.0
    # X rate limits are per 15-minute window; 450/15min == 0.5/s for app-auth search.
    rate_limit: RateLimitConfig = RateLimitConfig(rate=0.5, capacity=5.0)
    retry: RetryConfig = RetryConfig(attempts=6, max_backoff=120.0)


class NewsConfig(BaseModel):
    enabled: bool = True
    feed_file: str | None = "data/news_feeds.txt"
    feeds: list[str] = Field(default_factory=list)
    newsapi_key: str = ""
    newsapi_base_url: str = "https://newsapi.org/v2"
    newsapi_enabled: bool = False
    newsapi_query: str = "stocks OR earnings OR nasdaq OR nyse"
    poll_interval: float = 120.0
    request_timeout: float = 20.0
    concurrency: int = Field(8, ge=1, description="Feeds fetched in parallel.")
    rate_limit: RateLimitConfig = RateLimitConfig(rate=5.0, capacity=20.0)
    retry: RetryConfig = RetryConfig(attempts=4)


class PolymarketConfig(BaseModel):
    enabled: bool = True
    gamma_url: str = "https://gamma-api.polymarket.com"
    clob_url: str = "https://clob.polymarket.com"
    # Only markets whose text mentions equities/tickers are worth scoring.
    tags: list[str] = Field(default_factory=lambda: ["business", "economy", "earnings", "tech"])
    market_limit: int = Field(100, ge=1, le=500)
    poll_interval: float = 180.0
    fetch_prices: bool = True
    rate_limit: RateLimitConfig = RateLimitConfig(rate=4.0, capacity=10.0)
    retry: RetryConfig = RetryConfig()


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    # Stream that collectors publish raw documents to.
    raw_stream: str = "adanos:raw"
    consumer_group: str = "adanos-workers"
    maxlen: int = Field(1_000_000, description="Approx stream cap; oldest trimmed.")
    dead_letter_stream: str = "adanos:raw:dlq"
    claim_idle_ms: int = Field(300_000, description="Reclaim messages pending this long.")
    cache_ttl: int = Field(15, description="API cache TTL in seconds.")


class DatabaseConfig(BaseModel):
    dsn: str = "postgresql+asyncpg://adanos:adanos@localhost:5432/adanos"
    pool_size: int = 10
    max_overflow: int = 10
    echo: bool = False
    statement_timeout_ms: int = 30_000


class ResolutionConfig(BaseModel):
    universe_file: str = "data/tickers.csv"
    # Names shorter than this are never matched by name alone.
    min_name_length: int = 4
    # Tickers that collide with everyday words need a cashtag or strong context.
    require_context_for_ambiguous: bool = True
    context_window: int = Field(120, description="Characters either side of a hit to inspect.")
    min_context_score: float = Field(1.0, description="Keyword weight needed to accept a match.")
    max_mentions_per_doc: int = 12
    use_zero_shot: bool = False
    zero_shot_model: str = "typeform/distilbert-base-uncased-mnli"
    zero_shot_threshold: float = 0.6


class SentimentConfig(BaseModel):
    # Social: VADER + Twitter-RoBERTa weighted ensemble.
    vader_weight: float = Field(0.35, ge=0, le=1)
    roberta_weight: float = Field(0.65, ge=0, le=1)
    social_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    news_model: str = "ProsusAI/finbert"
    device: str = Field("cpu", description="cpu | cuda | mps")
    batch_size: int = 32
    max_length: int = 256
    enable_transformers: bool = True
    # Below this |score| a mention is treated as neutral noise.
    neutral_band: float = 0.05
    lexicon_file: str | None = "data/finance_lexicon.json"
    # When a post is dense in finance-lexicon terms, shift ensemble weight
    # toward VADER, which is the only component that knows those terms.
    domain_weighting: bool = True
    # Most VADER weight the shift can reach, whatever the term count.
    max_domain_vader_weight: float = Field(0.7, ge=0.0, le=1.0)


class AggregationConfig(BaseModel):
    buckets: list[str] = Field(default_factory=lambda: ["5m", "1h", "1d"])
    # Weight = source_credibility * engagement_weight * recency_decay.
    engagement_log_base: float = 10.0
    half_life_minutes: float = 120.0
    source_credibility: dict[str, float] = Field(
        default_factory=lambda: {
            "news": 1.0,
            "polymarket": 0.9,
            "reddit": 0.6,
            "x": 0.5,
        }
    )
    min_mentions_for_signal: int = 3
    rollup_interval: float = 60.0


class PipelineConfig(BaseModel):
    """Settings for the worker that drains the queue."""

    batch_size: int = 64
    block_ms: int = 5_000
    concurrency: int = 4
    max_deliveries: int = Field(5, description="Deliveries before a message is dead-lettered.")


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    default_window: str = "1h"
    max_tickers_per_request: int = 50


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ADANOS_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "dev"
    log_level: str = "INFO"
    log_json: bool = False

    reddit: RedditConfig = RedditConfig()
    x: XConfig = XConfig()
    news: NewsConfig = NewsConfig()
    polymarket: PolymarketConfig = PolymarketConfig()

    redis: RedisConfig = RedisConfig()
    database: DatabaseConfig = DatabaseConfig()

    resolution: ResolutionConfig = ResolutionConfig()
    sentiment: SentimentConfig = SentimentConfig()
    aggregation: AggregationConfig = AggregationConfig()
    pipeline: PipelineConfig = PipelineConfig()
    api: APIConfig = APIConfig()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
