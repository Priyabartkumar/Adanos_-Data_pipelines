"""VADER, tuned for finance text.

VADER's value here is not accuracy in isolation — it is that it is cheap,
deterministic, and reads the things a transformer trained on general text does
not: slang, emoji runs, ALL CAPS, repeated punctuation. On WallStreetBets that
is most of the signal. It also degrades gracefully: no model download, no GPU,
microseconds per post, so it is the fallback whenever the transformer is
unavailable.

Finance adaptation happens in three places: the lexicon (see `lexicon.py`),
the booster list, and a light pre-processing pass that normalises the ways these
sources write (emoji, cashtags, percentages).
"""

from __future__ import annotations

import re
from functools import lru_cache

from adanos.config import SentimentConfig
from adanos.logging_setup import get_logger
from adanos.schemas import SentimentScore
from adanos.sentiment.lexicon import BEARISH, BOOSTERS, BULLISH, load_lexicon_file

log = get_logger(__name__)

MODEL_NAME = "vader-finance"

# Emoji that carry directional meaning on these sources. VADER has emoji support
# but not these conventions, where a rocket is a price prediction.
_EMOJI_SENTIMENT = {
    "\U0001F680": " bullish ",       # rocket
    "\U0001F315": " moon ",          # full moon
    "\U0001F319": " moon ",          # crescent moon
    "\U0001F4C8": " rallying ",      # chart up
    "\U0001F4C9": " plunging ",      # chart down
    "\U0001F48E": " diamond hands ", # gem
    "\U0001F990": " diamond hands ", # shrimp/lobster (hold meme)
    "\U0001F43B": " bearish ",       # bear
    "\U0001F402": " bullish ",       # ox
    "\U0001F437": " bearish ",       # pig (slaughter meme)
    "\U0001F9FB": " paper hands ",   # roll of paper
    "\U0001F92E": " selling ",       # vomiting
    "\U0001F525": " surging ",       # fire
    "\U0001F4B0": " profit ",        # money bag
    "\U0001F4B8": " losses ",        # money with wings
    "\U0001FAE1": " paper hands ",   # saluting (cope)
    "\U0001F622": " losses ",        # crying
    "\U0001F621": " bearish ",       # angry
}

# "$AAPL" -> "AAPL": the dollar sign is a tag, not a price, and VADER's
# punctuation handling treats it as emphasis otherwise.
_CASHTAG_RE = re.compile(r"\$([A-Za-z]{1,6})\b")
# "+12%" and "-8%" are directional statements VADER cannot read.
_PCT_UP_RE = re.compile(r"\+\s?(\d+(?:\.\d+)?)\s?%")
_PCT_DOWN_RE = re.compile(r"-\s?(\d+(?:\.\d+)?)\s?%")
_URL_RE = re.compile(r"https?://\S+")
_WS_RE = re.compile(r"\s+")


@lru_cache(maxsize=4)
def _build_analyzer(lexicon_file: str | None) -> object:
    """One analyzer per process, with the finance lexicon merged in."""
    from vaderSentiment import vaderSentiment as vader_module
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    updates = load_lexicon_file(lexicon_file)
    analyzer.lexicon.update(updates)

    # BOOSTER_DICT scales the word that follows rather than scoring itself, and
    # vaderSentiment keeps it at module scope, not on the analyzer. Mutating it
    # is process-wide, which is what we want: one analyzer per process anyway.
    boosters = getattr(vader_module, "BOOSTER_DICT", None)
    if isinstance(boosters, dict):
        boosters.update(BOOSTERS)
        booster_count = len(BOOSTERS)
    else:
        # A future release may move it; losing the boosters is survivable.
        log.warning("vader.booster_dict_missing", library="vaderSentiment")
        booster_count = 0

    log.info(
        "vader.ready",
        lexicon_terms=len(analyzer.lexicon),
        finance_terms=len(updates),
        boosters=booster_count,
    )
    return analyzer


def preprocess(text: str) -> str:
    """Normalise source conventions into words VADER's lexicon knows."""
    if not text:
        return ""
    cleaned = _URL_RE.sub(" ", text)
    for emoji, replacement in _EMOJI_SENTIMENT.items():
        if emoji in cleaned:
            cleaned = cleaned.replace(emoji, replacement)
    cleaned = _PCT_UP_RE.sub(lambda m: f" up {m.group(1)} percent gains ", cleaned)
    cleaned = _PCT_DOWN_RE.sub(lambda m: f" down {m.group(1)} percent losses ", cleaned)
    cleaned = _CASHTAG_RE.sub(r"\1", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


class VaderScorer:
    """Lexicon-and-rules scorer. Cheap, deterministic, always available."""

    name = MODEL_NAME

    def __init__(self, cfg: SentimentConfig | None = None) -> None:
        from adanos.config import get_settings

        self._cfg = cfg or get_settings().sentiment
        self._analyzer = _build_analyzer(self._cfg.lexicon_file)

    def score(self, text: str) -> SentimentScore:
        processed = preprocess(text)
        if not processed:
            return SentimentScore(compound=0.0, neutral=1.0, model_name=self.name)

        scores = self._analyzer.polarity_scores(processed)  # type: ignore[attr-defined]
        compound = float(scores["compound"])
        return SentimentScore(
            compound=max(-1.0, min(1.0, compound)),
            positive=float(scores["pos"]),
            negative=float(scores["neg"]),
            neutral=float(scores["neu"]),
            label=label_for(compound, self._cfg.neutral_band),
            model_name=self.name,
            # The ensemble uses this to decide how much to trust this score.
            components={"domain_terms": float(count_domain_terms(processed))},
        )

    def score_batch(self, texts: list[str]) -> list[SentimentScore]:
        """No real batching to exploit; VADER is per-document by nature."""
        return [self.score(text) for text in texts]


# Multi-word entries have to be searched for; single words are matched on the
# token set, which is far cheaper over a long post.
_DOMAIN_SINGLE: frozenset[str] = frozenset(
    term for term in (*BULLISH, *BEARISH) if " " not in term
)
_DOMAIN_PHRASES: tuple[str, ...] = tuple(
    term for term in (*BULLISH, *BEARISH) if " " in term
)
_WORD_SPLIT = re.compile(r"[^a-z0-9$+%-]+")


def count_domain_terms(text: str) -> int:
    """How many finance-lexicon terms appear in the text.

    This is the ensemble's evidence that VADER knows something about this
    particular sentence that a general-purpose model does not: "crush estimates",
    "rug pull" and "diamond hands" are in the finance lexicon and essentially
    absent from the data a general sentiment model was trained on.
    """
    if not text:
        return 0
    low = text.lower()
    tokens = set(_WORD_SPLIT.split(low))
    hits = len(tokens & _DOMAIN_SINGLE)
    hits += sum(1 for phrase in _DOMAIN_PHRASES if phrase in low)
    return hits


def label_for(compound: float, neutral_band: float = 0.05) -> str:
    if compound > neutral_band:
        return "bullish"
    if compound < -neutral_band:
        return "bearish"
    return "neutral"
