"""Context disambiguation. A name match never counts on its own.

The problem: "I ate an apple" and "Apple missed on services revenue" both
contain the name of a company. Keyword counting alone over-fires on the first
and under-fires on short posts, so the check runs in layers and stops as soon
as one of them is decisive:

1. **Method trust.** A cashtag is self-evident; accept it and skip the rest.
   Polymarket market metadata is likewise already resolved.
2. **Negative context.** Words that actively indicate the wrong sense ("ate",
   "pie", "orchard" near Apple; "zoo" near Amazon) reject the match outright.
   This layer is what stops recipe posts.
3. **Financial context.** Generic finance vocabulary near the match ("earnings",
   "calls", "price target") plus the ticker's own `context_terms` ("iphone",
   "tim cook") accumulate weight. Enough weight accepts the match.
4. **Zero-shot fallback.** Only for matches that are ambiguous *and* landed in
   the undecided middle. A small NLI model asks whether the text is about a
   public company. Off by default: it costs an inference per uncertain match,
   so it is enabled when precision matters more than throughput.

A match that reaches the end undecided is rejected when the name is ambiguous
and accepted with reduced confidence when it is not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from adanos.config import ResolutionConfig
from adanos.logging_setup import get_logger
from adanos.resolution.extractor import Candidate
from adanos.resolution.universe import TickerUniverse
from adanos.schemas import DocKind, MatchMethod, Source

log = get_logger(__name__)

# Generic finance vocabulary, weighted by how strongly it implies an equity
# discussion. "earnings" is near-conclusive; "market" could be a farmers' market.
FINANCE_KEYWORDS: dict[str, float] = {
    # Hard signals: these essentially only occur in a markets context.
    "earnings": 1.5, "eps": 1.5, "guidance": 1.5, "pre-market": 1.5,
    "premarket": 1.5, "after-hours": 1.5, "price target": 1.5, "shareholder": 1.5,
    "market cap": 1.5, "p/e": 1.5, "ex-dividend": 1.5, "short interest": 1.5,
    "quarterly results": 1.5, "sec filing": 1.5, "10-k": 1.5, "10-q": 1.5,
    "8-k": 1.5, "analyst": 1.4, "downgrade": 1.4, "upgrade": 1.4,
    "buyback": 1.4, "dividend": 1.4, "valuation": 1.3, "revenue": 1.3,
    "margins": 1.3, "guidance cut": 1.5, "beat estimates": 1.5,
    # Trading vocabulary.
    "calls": 1.2, "puts": 1.2, "strike": 1.0, "expiry": 1.0, "iv": 0.8,
    "leaps": 1.2, "covered call": 1.3, "short squeeze": 1.3, "squeeze": 0.8,
    "shares": 1.1, "stock": 1.2, "stocks": 1.2, "ticker": 1.4, "equity": 1.2,
    "position": 0.8, "portfolio": 1.0, "holdings": 1.0, "cost basis": 1.3,
    "bagholder": 1.2, "diamond hands": 1.2, "tendies": 1.2, "yolo": 0.8,
    "dd": 0.9, "due diligence": 1.2, "catalyst": 1.0, "float": 0.8,
    # Corporate events.
    "ceo": 1.0, "cfo": 1.2, "ipo": 1.2, "merger": 1.3, "acquisition": 1.2,
    "spinoff": 1.3, "layoffs": 0.9, "guidance raise": 1.5, "split": 0.9,
    "s-1": 1.4, "insider selling": 1.4, "insider buying": 1.4,
    # Price action.
    "rally": 0.9, "selloff": 1.1, "dip": 0.8, "ath": 1.1, "all-time high": 1.1,
    "resistance": 0.9, "support": 0.6, "breakout": 0.9, "pullback": 1.0,
    "bullish": 1.1, "bearish": 1.1, "moon": 0.6, "rug": 0.7,
    # Market structure.
    "nasdaq": 1.4, "nyse": 1.4, "s&p": 1.3, "dow": 1.1, "russell": 1.2,
    "etf": 1.1, "index": 0.7, "futures": 1.0, "options": 1.1,
    "hedge fund": 1.2, "institutional": 1.1, "fed": 0.8, "rate cut": 0.9,
}

# Senses that rule a match out. Keyed by the lowercased surface form, because
# the wrong sense is specific to the word: "apple" has a fruit problem,
# "amazon" has a river problem, "visa" has a travel-document problem.
NEGATIVE_CONTEXT: dict[str, tuple[str, ...]] = {
    "apple": ("ate", "eating", "eat ", "pie", "cider", "orchard", "fruit", "juice",
              "crisp", "sauce", "tree", "bobbing", "caramel", "recipe", "snack",
              "banana", "oranges", "grocery", "lunch", "bushel"),
    "amazon": ("rainforest", "river", "jungle", "deforestation", "basin",
               "tribe", "brazil", "ecuador", "amazonian", "parrot"),
    "visa": ("passport", "immigration", "embassy", "consulate", "h1b", "h-1b",
             "green card", "work permit", "tourist", "expired", "sponsorship",
             "applicant", "citizenship"),
    "target": ("price target", "targets", "targeting", "on target", "target audience",
               "target date", "soft target", "easy target"),
    "gap": ("gap up", "gap down", "gap fill", "the gap between", "wage gap",
            "gender gap", "generation gap", "bridge the gap", "gap year"),
    "shell": ("shell script", "shell company", "seashell", "shell game",
              "bash shell", "nutshell", "shellfish", "shell out"),
    "ford": ("ford the river", "henry ford", "harrison ford", "ford escort"),
    "block": ("block chain", "city block", "road block", "building block",
              "block party", "writer's block", "blocked", "blocking", "block list"),
    "match": ("match the", "matching", "tennis match", "boxing match", "matchstick",
              "match day", "mix and match", "match up", "football match"),
    "square": ("square feet", "square foot", "square meter", "town square",
               "square root", "times square", "square one", "fair and square"),
    "unity": ("unity government", "national unity", "in unity", "unity of"),
    "snap": ("snap decision", "snapped", "snapping", "snap back", "oh snap",
             "snap benefits", "cold snap"),
    "zoom": ("zoom in", "zoom out", "zoom lens", "zoomed", "zooming"),
    "delta": ("delta variant", "delta force", "river delta", "delta hedge",
              "delta neutral", "nile delta"),
    "arm": ("arm chair", "his arm", "her arm", "their arm", "broke my arm",
            "arm wrestling", "firearm", "up in arms", "arm's length"),
    "core": ("core value", "apple core", "core team", "hard core", "core memory",
             "core concept", "to the core"),
    "open": ("open source", "open the", "wide open", "open letter", "open bar",
             "open house", "open mind", "us open", "open ended"),
    "key": ("key point", "keyboard", "car key", "key takeaway", "house key",
            "key role", "low-key", "key west"),
    "well": ("as well", "well done", "oil well", "very well", "well known",
             "get well", "well being", "just as well"),
    "sun": ("sun rise", "sunrise", "sunset", "sunshine", "the sun is", "sunny",
            "sunburn", "solar"),
    "moon": ("the moon is", "full moon", "moonlight", "lunar", "moon landing"),
    "general": ("in general", "general public", "general idea", "attorney general",
                "general election", "general manager", "general rule"),
    "american": ("american people", "american dream", "north american", "american history",
                 "south american", "latin american", "african american"),
    "united": ("united states", "united kingdom", "united nations", "manchester united"),
    "first": ("at first", "first time", "first of", "the first", "first place"),
    "life": ("real life", "my life", "life insurance", "life is", "shelf life",
             "quality of life", "life cycle"),
    "hope": ("i hope", "hoping", "hopefully", "no hope", "lose hope"),
    "tesla": ("nikola tesla", "tesla coil", "tesla unit", "magnetic"),
    "nvidia": (),  # kept so a curated-but-empty entry is explicit
    "crocs": ("wearing crocs", "pair of crocs"),
    "chewy": ("chewy texture", "too chewy"),
    "oracle": ("oracle of delphi", "the oracle said", "oracle bone"),
    "range": ("mountain range", "firing range", "range of motion", "driving range",
              "free range", "in range", "out of range"),
    "cost": ("cost of living", "at all cost", "how much does", "cost me"),
    "pioneer": ("pioneer spirit", "pioneering"),
    "wave": ("ocean wave", "wave of", "waving", "sound wave", "heat wave"),
    "vice": ("vice president", "vice versa", "vice chair"),
    "host": ("the host", "hosting", "web host", "host of"),
    "jack": ("jack up", "car jack", "jack of all", "jumping jack"),
    "guess": ("i guess", "my guess", "guessing", "best guess"),
    "play": ("play the", "playing", "game play", "play out", "fair play"),
    "post": ("this post", "op's post", "blog post", "post office", "posted"),
    "real": ("real life", "for real", "real quick", "real estate", "keep it real"),
    "run": ("run out", "running", "long run", "home run", "run into"),
    "turn": ("in turn", "turn out", "my turn", "turning", "turn around"),
    "team": ("my team", "the team", "team up", "football team", "team member"),
    "edit": ("edit:", "edited", "editing", "edit to add"),
    "big": ("big deal", "big time", "too big", "big picture"),
    "car": ("my car", "the car", "car loan", "new car"),
    "eye": ("my eye", "keep an eye", "eye on", "naked eye"),
    "man": ("the man", "a man", "man up", "old man", "man made"),
    "low": ("too low", "low key", "all time low", "low end"),
    "new": ("brand new", "the new", "what's new", "new york"),
    "us": ("the us", "in us", "us dollar", "us market", "us government", "let us"),
}

def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    r"""A word-boundary matcher for a negative phrase.

    Substring matching was the original approach and it was wrong: "beat
    estimates" contains "eat ", so every genuine earnings headline about Apple
    was being thrown out as a recipe. \b on each end fixes that, and the phrase
    is escaped because entries contain '.' and '-'.
    """
    return re.compile(rf"\b{re.escape(phrase.strip())}\b")


@lru_cache(maxsize=4096)
def _compiled_negatives(surface: str) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Compiled negative patterns for one surface form, cached per process."""
    return tuple(
        (phrase, _phrase_pattern(phrase)) for phrase in NEGATIVE_CONTEXT.get(surface, ())
    )


@dataclass(slots=True)
class ContextVerdict:
    """The outcome of the check for one candidate."""

    accepted: bool
    confidence: float
    score: float
    keywords: list[str]
    reason: str


class ContextChecker:
    """Decides whether a candidate really refers to the company."""

    def __init__(self, cfg: ResolutionConfig, universe: TickerUniverse) -> None:
        self._cfg = cfg
        self._universe = universe
        self._zero_shot: object | None = None

    # ------------------------------------------------------------------- public

    def check(
        self,
        candidate: Candidate,
        text: str,
        *,
        source: Source,
        kind: DocKind,
        channel: str | None = None,
    ) -> ContextVerdict:
        """Run the layers in order and return the first decisive verdict."""
        # 1. A cashtag is its own evidence.
        if candidate.method in (MatchMethod.CASHTAG, MatchMethod.MARKET_METADATA):
            return ContextVerdict(True, 1.0, 0.0, [], "explicit_symbol")

        window = self._window(text, candidate)
        low_window = window.lower()
        low_full = text.lower()
        surface = (candidate.surface or candidate.matched_text).lower()
        entry = self._universe.get(candidate.ticker)
        ambiguous = bool(entry and entry.is_ambiguous)

        # 2. A wrong-sense word nearby rejects the match outright.
        negative = self._negative_hit(candidate, low_window)
        if negative:
            return ContextVerdict(False, 0.0, 0.0, [negative], f"negative_context:{negative}")

        # 3. Accumulate financial context from the text itself.
        text_score, keywords = self._score_context(low_window, low_full, candidate.ticker)

        # Where a document arrived is evidence, but how much depends on the
        # source. A curated news feed or a Polymarket business market only ever
        # carries financial content, so arriving there is structural evidence on
        # its own. A subreddit is not: people discuss shoes and lunch in r/stocks
        # too, so that bonus can only *help* a match over the line and never
        # carry one there alone — otherwise "bought new Crocs, so comfy" posted
        # to r/stocks becomes a CROX mention on the strength of the subreddit.
        channel_bonus = self._channel_bonus(source, channel)
        score = text_score + channel_bonus
        if channel_bonus:
            keywords.append(f"channel:{channel}")

        threshold = self._cfg.min_context_score
        # An unambiguous name is cheap to accept: "Nvidia" has no other sense.
        if not ambiguous:
            threshold *= 0.5

        has_evidence = text_score > 0 or self._source_is_structural_evidence(source)
        if score >= threshold and (has_evidence or not ambiguous):
            # Confidence rises with evidence but never reaches a cashtag's 1.0.
            confidence = min(0.95, 0.55 + 0.1 * score)
            return ContextVerdict(True, confidence, score, keywords, "financial_context")

        # 4. Undecided. The zero-shot model gets the hard cases when enabled.
        if self._cfg.use_zero_shot and ambiguous:
            verdict = self._zero_shot_check(window, candidate.ticker, score, keywords)
            if verdict is not None:
                return verdict

        if ambiguous and self._cfg.require_context_for_ambiguous:
            return ContextVerdict(False, 0.0, score, keywords, "insufficient_context")

        # Unambiguous name, thin context: keep it, but say so in the confidence.
        if candidate.method == MatchMethod.BARE_TICKER:
            # A bare symbol with no supporting context is the weakest evidence
            # there is. Rejecting it is what keeps "ON" and "IT" out of the data.
            return ContextVerdict(False, 0.0, score, keywords, "bare_ticker_no_context")

        return ContextVerdict(True, 0.5, score, keywords, "weak_context")

    # ------------------------------------------------------------------ layers

    def _window(self, text: str, candidate: Candidate) -> str:
        """The text around the match. Context far away is usually a different topic."""
        size = self._cfg.context_window
        start = max(0, candidate.span_start - size)
        end = min(len(text), candidate.span_end + size)
        return text[start:end]

    def _negative_hit(self, candidate: Candidate, low_window: str) -> str | None:
        """Check the wrong-sense phrases for every name this ticker goes by.

        Keyed on the surface form alone, "The Gap" would miss the entries filed
        under "gap", so each of the ticker's own names is checked as well.
        """
        for surface in self._surfaces_for(candidate):
            for phrase, pattern in _compiled_negatives(surface):
                if pattern.search(low_window):
                    return phrase
        return None

    def _surfaces_for(self, candidate: Candidate) -> list[str]:
        """The matched text, plus every name the universe holds for the ticker."""
        forms = {(candidate.surface or candidate.matched_text).lower()}
        entry = self._universe.get(candidate.ticker)
        if entry is not None:
            for name in entry.all_names():
                forms.add(name.lower())
                # "The Gap" also files under "gap": check the bare last word.
                parts = name.lower().split()
                if len(parts) > 1:
                    forms.add(parts[-1])
        return [f for f in forms if f]

    def _score_context(
        self, low_window: str, low_full: str, ticker: str
    ) -> tuple[float, list[str]]:
        """Sum the weight of finance vocabulary near the match.

        Generic vocabulary counts only inside the window; a ticker's own context
        terms count anywhere in the document, because "Tim Cook" in paragraph one
        still tells you that "Apple" in paragraph three is the company.
        """
        score = 0.0
        hits: list[str] = []

        for keyword, weight in FINANCE_KEYWORDS.items():
            if keyword in low_window:
                score += weight
                hits.append(keyword)

        for term in self._universe.context_terms(ticker):
            term_low = term.lower()
            if term_low and term_low in low_full:
                # Company-specific terms are the strongest non-cashtag evidence.
                score += 2.0
                hits.append(term_low)

        return score, hits[:10]

    @staticmethod
    def _source_is_structural_evidence(source: Source) -> bool:
        """True for sources that publish nothing but financial content.

        The feed list is curated finance publishers and the Polymarket tags are
        business markets, so for those the source itself substitutes for finance
        vocabulary in the text. Reddit and X carry everything, so they do not.
        """
        return source in (Source.NEWS, Source.POLYMARKET)

    @staticmethod
    def _channel_bonus(source: Source, channel: str | None) -> float:
        """Credit for arriving somewhere that is only ever about markets."""
        if source is Source.POLYMARKET:
            return 1.0
        if source is Source.NEWS:
            # The feed list is curated finance publishers.
            return 1.0
        if source is Source.REDDIT and channel:
            # Every configured subreddit is a finance subreddit, but the
            # dedicated trading ones are the strongest signal.
            strong = {
                "wallstreetbets", "stocks", "investing", "options", "thetagang",
                "stockmarket", "pennystocks", "securityanalysis", "valueinvesting",
                "wallstreetbetsogs", "shortsqueeze", "spacs",
            }
            return 1.0 if channel.lower() in strong else 0.5
        if source is Source.X:
            # The query was a cashtag search, so the match is already in context.
            return 0.5
        return 0.0

    def _zero_shot_check(
        self, window: str, ticker: str, score: float, keywords: list[str]
    ) -> ContextVerdict | None:
        """Ask an NLI model whether this text is about a public company."""
        classifier = self._load_zero_shot()
        if classifier is None:
            return None

        entry = self._universe.get(ticker)
        company = entry.name if entry else ticker
        labels = [
            f"the company {company} and its stock",
            "something else with the same name",
        ]
        try:
            result = classifier(window[:512], candidate_labels=labels, multi_label=False)
        except Exception as exc:  # noqa: BLE001 - never let the model break matching
            log.warning("context.zero_shot_failed", error=str(exc))
            return None

        top_label = result["labels"][0]
        confidence = float(result["scores"][0])
        is_company = top_label == labels[0]

        if is_company and confidence >= self._cfg.zero_shot_threshold:
            return ContextVerdict(
                True,
                min(0.9, confidence),
                score,
                [*keywords, "zero_shot"],
                "zero_shot_company",
            )
        if not is_company and confidence >= self._cfg.zero_shot_threshold:
            return ContextVerdict(
                False, 0.0, score, [*keywords, "zero_shot"], "zero_shot_other_sense"
            )
        return None

    def _load_zero_shot(self) -> object | None:
        if self._zero_shot is not None:
            return self._zero_shot
        self._zero_shot = _build_zero_shot(self._cfg.zero_shot_model)
        return self._zero_shot


@lru_cache(maxsize=2)
def _build_zero_shot(model_name: str) -> object | None:
    """Load the NLI pipeline once per process."""
    try:
        from transformers import pipeline

        classifier = pipeline("zero-shot-classification", model=model_name, device=-1)
        log.info("context.zero_shot_loaded", model=model_name)
        return classifier
    except Exception as exc:  # noqa: BLE001 - optional component
        log.warning("context.zero_shot_unavailable", model=model_name, error=str(exc))
        return None
