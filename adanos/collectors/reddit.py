"""Reddit collector, built on asyncpraw.

Reads new submissions and their comment trees from WallStreetBets and the other
configured subreddits. Each subreddit is its own channel with its own cursor, so
a rate-limited or private subreddit does not stall the rest.

Reddit's listing API only reaches ~1000 items back, so `fetch_older` paginates
with `after` until the listing runs out and then reports the backfill complete.
Deeper history needs Pushshift-style archives, which is a separate loader.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from adanos.bus.streams import RawStreamProducer
from adanos.collectors.base import BaseCollector, FetchPage
from adanos.collectors.cursors import Cursor, CursorStore
from adanos.collectors.retry import PermanentSourceError, TransientSourceError
from adanos.config import RedditConfig
from adanos.schemas import DocKind, Engagement, RawDocument, Source

# Bodies Reddit uses for removed content: no text to score.
_EMPTY_BODIES = frozenset({"[deleted]", "[removed]", "", "[deleted by user]"})


class RedditCollector(BaseCollector):
    source = Source.REDDIT

    def __init__(
        self,
        cfg: RedditConfig,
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
        self._reddit: Any | None = None
        self._subreddits = self._load_subreddits(cfg)

    @staticmethod
    def _load_subreddits(cfg: RedditConfig) -> list[str]:
        """Config list plus an optional file, so the 60+ list lives outside code."""
        names = list(cfg.subreddits)
        if cfg.subreddit_file:
            path = Path(cfg.subreddit_file)
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    name = line.strip().lstrip("r/").lower()
                    if name and not name.startswith("#"):
                        names.append(name)
        # Dedupe, preserving order.
        return list(dict.fromkeys(names))

    def channels(self) -> list[str]:
        return self._subreddits

    async def setup(self) -> None:
        # Imported here, not at module scope: asyncpraw pulls in a lot, and the
        # pipeline must start even when Reddit is disabled in config.
        import asyncpraw

        if not self._cfg.client_id or not self._cfg.client_secret:
            raise PermanentSourceError("reddit client_id/client_secret not configured")

        kwargs: dict[str, Any] = {
            "client_id": self._cfg.client_id,
            "client_secret": self._cfg.client_secret,
            "user_agent": self._cfg.user_agent,
            # asyncpraw's own limiter would sleep on top of ours; we own the pacing.
            "ratelimit_seconds": 5,
            "timeout": 30,
        }
        if self._cfg.username and self._cfg.password:
            kwargs["username"] = self._cfg.username
            kwargs["password"] = self._cfg.password

        self._reddit = asyncpraw.Reddit(**kwargs)
        self._reddit.read_only = not (self._cfg.username and self._cfg.password)
        self.log.info("reddit.ready", subreddits=len(self._subreddits), read_only=self._reddit.read_only)

    async def teardown(self) -> None:
        if self._reddit is not None:
            await self._reddit.close()
            self._reddit = None

    async def fetch_new(self, channel: str, cursor: Cursor) -> FetchPage:
        """Newest submissions in a subreddit, plus comments when enabled."""
        if self._reddit is None:
            raise TransientSourceError("reddit client not initialised")

        async def _call() -> FetchPage:
            subreddit = await self._reddit.subreddit(channel, fetch=False)
            docs: list[RawDocument] = []
            seen_older = False

            async for submission in subreddit.new(limit=self._cfg.submission_limit):
                created = datetime.fromtimestamp(float(submission.created_utc), tz=UTC)
                # The listing is newest-first: once we cross the watermark the
                # rest of the page is already stored, so stop paging.
                if not cursor.is_new(created):
                    seen_older = True
                    break
                docs.append(self._submission_to_doc(submission, channel, created))

                if self._cfg.fetch_comments:
                    docs.extend(await self._collect_comments(submission, channel))

            return FetchPage(documents=docs, has_more=not seen_older)

        return await self.guarded(_call)

    async def fetch_older(self, channel: str, cursor: Cursor) -> FetchPage:
        """Page backwards through the `new` listing using Reddit's `after` token."""
        if self._reddit is None:
            raise TransientSourceError("reddit client not initialised")

        async def _call() -> FetchPage:
            subreddit = await self._reddit.subreddit(channel, fetch=False)
            params = {"after": cursor.cursor} if cursor.cursor else {}
            docs: list[RawDocument] = []
            last_fullname: str | None = None

            async for submission in subreddit.new(limit=self._cfg.submission_limit, params=params):
                created = datetime.fromtimestamp(float(submission.created_utc), tz=UTC)
                docs.append(self._submission_to_doc(submission, channel, created))
                last_fullname = submission.fullname
                if self._cfg.fetch_comments:
                    docs.extend(await self._collect_comments(submission, channel))

            # Reddit caps listings near 1000 items; an empty page means we hit it.
            return FetchPage(
                documents=docs,
                next_cursor=last_fullname,
                has_more=bool(last_fullname) and len(docs) > 0,
            )

        page = await self.guarded(_call)
        # Backfill advances by the listing token, not by timestamp.
        if page.next_cursor:
            cursor.cursor = page.next_cursor
        return page

    async def _collect_comments(self, submission: Any, channel: str) -> list[RawDocument]:
        """Flatten a submission's comment tree into documents."""
        docs: list[RawDocument] = []
        try:
            await submission.load()
            # Resolving every MoreComments is expensive; limit=0 drops the stubs
            # and keeps the comments already in the tree.
            await submission.comments.replace_more(limit=0)
            comments = submission.comments.list()
        except Exception as exc:  # noqa: BLE001 - a bad tree must not lose the submission
            self.log.debug("reddit.comments_failed", submission=getattr(submission, "id", "?"), error=str(exc))
            return docs

        for comment in comments[: self._cfg.comment_limit]:
            body = getattr(comment, "body", "") or ""
            if body.strip() in _EMPTY_BODIES:
                continue
            created_utc = getattr(comment, "created_utc", None)
            if created_utc is None:
                continue
            docs.append(
                RawDocument(
                    source=Source.REDDIT,
                    kind=DocKind.COMMENT,
                    source_id=f"t1_{comment.id}",
                    text=body,
                    url=f"https://reddit.com{getattr(comment, 'permalink', '')}",
                    author=str(getattr(comment, "author", None) or "[deleted]"),
                    created_at=datetime.fromtimestamp(float(created_utc), tz=UTC),
                    channel=channel,
                    engagement=Engagement(score=int(getattr(comment, "score", 0) or 0)),
                    meta={
                        "submission_id": getattr(submission, "id", None),
                        "parent_id": getattr(comment, "parent_id", None),
                        "is_submitter": bool(getattr(comment, "is_submitter", False)),
                        "depth": getattr(comment, "depth", None),
                    },
                )
            )
        return docs

    def _submission_to_doc(self, submission: Any, channel: str, created: datetime) -> RawDocument:
        body = getattr(submission, "selftext", "") or ""
        if body.strip() in _EMPTY_BODIES:
            body = ""
        title = getattr(submission, "title", "") or ""
        return RawDocument(
            source=Source.REDDIT,
            kind=DocKind.SUBMISSION,
            source_id=submission.fullname,
            title=title,
            # Link posts carry their signal in the title alone.
            text=body or title,
            url=f"https://reddit.com{getattr(submission, 'permalink', '')}",
            author=str(getattr(submission, "author", None) or "[deleted]"),
            created_at=created,
            channel=channel,
            engagement=Engagement(
                score=int(getattr(submission, "score", 0) or 0),
                comments=int(getattr(submission, "num_comments", 0) or 0),
            ),
            meta={
                "flair": getattr(submission, "link_flair_text", None),
                "upvote_ratio": getattr(submission, "upvote_ratio", None),
                "over_18": bool(getattr(submission, "over_18", False)),
                "is_self": bool(getattr(submission, "is_self", True)),
                "external_url": getattr(submission, "url", None),
            },
        )
