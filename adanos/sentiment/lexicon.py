"""Financial and trading-slang lexicon for VADER.

VADER ships a general-purpose social-media lexicon. On finance text it is wrong
in both directions: it does not know "calls", "puts", "rug" or "tendies" at all,
and it mis-scores words whose market sense inverts their ordinary one — "bear"
reads as a neutral animal, "short" as a neutral length, "crash" as merely
negative when in markets it is severe.

Scores use VADER's own scale, roughly -4 to +4, so they drop straight into the
existing lexicon. Values were set to be deliberately conservative: a single slang
word should tilt a sentence, not decide it.

The booster and negation entries extend VADER's modifier handling rather than
its word list, because "not selling" and "about to dump" are the common shapes
on these sources.
"""

from __future__ import annotations

import json
from pathlib import Path

from adanos.logging_setup import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Bullish vocabulary
# ---------------------------------------------------------------------------
BULLISH: dict[str, float] = {
    # Positions and intent.
    "calls": 1.8, "call": 0.6, "long": 1.3, "longs": 1.3, "longing": 1.2,
    "buying": 1.5, "buy": 1.5, "bought": 1.2, "accumulate": 1.6,
    "accumulating": 1.6, "loading": 1.5, "loaded": 1.4, "adding": 1.2,
    "averaged down": 0.8, "dca": 0.8, "leaps": 1.4, "yolo": 1.2,
    "all in": 1.8, "diamond hands": 2.5, "hodl": 1.8, "holding": 0.8,
    "buy the dip": 2.0, "btfd": 2.2, "bullish": 3.0, "bull": 2.0,
    "bulls": 1.8, "bull case": 1.8, "bull run": 2.4, "bullrun": 2.4,
    # Price action and outcomes.
    "moon": 2.8, "mooning": 3.0, "moonshot": 2.6, "to the moon": 3.2,
    "rocket": 2.4, "rockets": 2.2, "ripping": 2.2, "ripped": 2.0,
    "squeeze": 1.8, "short squeeze": 2.4, "gamma squeeze": 2.4,
    "breakout": 2.0, "breaking out": 2.0, "rally": 2.0, "rallying": 2.0,
    "surge": 2.4, "surged": 2.4, "surging": 2.4, "soar": 2.6, "soared": 2.6,
    "soaring": 2.6, "spike": 1.4, "spiked": 1.4, "pop": 1.4, "popped": 1.6,
    "green": 1.4, "gains": 2.0, "gain": 1.6, "profit": 1.8, "profits": 1.8,
    "printing": 2.0, "tendies": 2.6, "bagger": 2.0, "multibagger": 2.6,
    "ath": 2.0, "all time high": 2.2, "all-time high": 2.2,
    "new high": 2.0, "52 week high": 1.8, "golden cross": 1.8,
    "up only": 2.4, "uponly": 2.4, "parabolic": 2.2, "melt up": 2.0,
    # Fundamentals and events.
    "beat": 2.2, "beats": 2.2, "beat estimates": 2.6, "crushed": 2.4,
    "crushes": 2.2, "blowout": 2.6, "blew out": 2.4, "record revenue": 2.4,
    "record profit": 2.4, "upgrade": 2.2, "upgraded": 2.2, "upgrades": 2.0,
    "outperform": 2.2, "overweight": 1.6, "raised guidance": 2.6,
    "guidance raise": 2.6, "raises guidance": 2.6, "buyback": 1.8,
    "buybacks": 1.8, "dividend increase": 1.8, "special dividend": 1.6,
    "undervalued": 1.8, "oversold": 1.2, "cheap": 1.0, "discount": 0.8,
    "moat": 1.4, "catalyst": 1.0, "approval": 1.6, "approved": 1.6,
    "partnership": 1.2, "contract win": 1.8, "beat and raise": 2.8,
    "insider buying": 1.8, "strong buy": 2.6, "price target raised": 2.2,
    # Base and participle forms both. VADER's base lexicon carries the ordinary
    # sense of several of these and gets the market sense backwards: "crush"
    # reads as violence, not as crushing estimates. Inflections are listed
    # explicitly rather than stemmed, because stemming would also collapse
    # distinctions the lexicon depends on ("short" vs "shorting" differ in force).
    "crush": 2.2, "smash": 2.2, "jump": 1.4, "jumps": 1.4, "jumped": 1.6,
    "climb": 1.4, "rebound": 1.8, "recover": 1.4, "accelerate": 1.6,
    "outpace": 1.8, "top": 1.2, "tops": 1.6, "topped": 1.6,
    "crushing": 2.4, "beating": 2.0, "smashing": 2.2, "topping": 1.8,
    "outpacing": 1.8, "accelerating": 1.8, "reaccelerating": 2.0,
    "climbing": 1.6, "recovering": 1.4, "rebounding": 1.8, "bouncing": 1.4,
    "outperforming": 2.2, "expanding": 1.2, "upgrading": 1.8,
    # Conviction.
    "conviction": 1.2, "best idea": 1.6, "no brainer": 1.8,
    "free money": 1.8, "easy money": 1.6, "generational": 1.4,
    "undervalued gem": 2.0, "sleeping giant": 1.6,
}

# ---------------------------------------------------------------------------
# Bearish vocabulary
# ---------------------------------------------------------------------------
BEARISH: dict[str, float] = {
    # Positions and intent.
    "puts": -1.8, "put": -0.5, "short": -1.4, "shorts": -1.4,
    "shorting": -1.6, "shorted": -1.4, "selling": -1.5, "sell": -1.5,
    "sold": -1.0, "dumping": -2.2, "dumped": -2.0, "dump": -2.0,
    "trimming": -0.8, "exiting": -1.2, "cutting losses": -1.6,
    "stopped out": -1.6, "bearish": -3.0, "bear": -2.0, "bears": -1.8,
    "bear case": -1.8, "bear market": -2.4, "bearmarket": -2.4,
    "paper hands": -1.4, "paperhands": -1.4, "capitulation": -2.2,
    "capitulated": -2.2, "panic selling": -2.6, "derisking": -1.0,
    # Price action and outcomes.
    "crash": -3.0, "crashed": -3.0, "crashing": -3.0, "collapse": -3.0,
    "collapsed": -3.0, "collapsing": -3.0, "plunge": -2.8, "plunged": -2.8,
    "plunging": -2.8, "tank": -2.4, "tanked": -2.6, "tanking": -2.6,
    "nosedive": -2.8, "freefall": -2.8, "free fall": -2.8,
    "bloodbath": -3.0, "massacre": -2.8, "wrecked": -2.4, "rekt": -2.4,
    "rug": -2.8, "rugged": -2.8, "rugpull": -3.0, "rug pull": -3.0,
    "red": -1.4, "bleeding": -2.2, "bleed": -2.0, "losses": -2.0,
    "loss": -1.6, "drawdown": -1.6, "underwater": -1.8, "bagholder": -2.2,
    "bagholding": -2.2, "holding bags": -2.2, "down bad": -2.4,
    "dead cat bounce": -1.8, "death cross": -2.0, "lower low": -1.6,
    "52 week low": -1.8, "all time low": -2.2, "new low": -1.8,
    "selloff": -2.2, "sell off": -2.0, "sell-off": -2.0, "correction": -1.4,
    "pullback": -1.0, "overvalued": -1.8, "overbought": -1.2,
    "bubble": -2.0, "froth": -1.4, "toppy": -1.4,
    # Fundamentals and events.
    "miss": -2.2, "missed": -2.2, "misses": -2.2, "miss estimates": -2.6,
    "downgrade": -2.2, "downgraded": -2.2, "downgrades": -2.0,
    "underperform": -2.2, "underweight": -1.6, "cut guidance": -2.6,
    "guidance cut": -2.6, "cuts guidance": -2.6, "lowered guidance": -2.6,
    "warning": -1.8, "profit warning": -2.6, "dilution": -2.2,
    "diluted": -1.8, "offering": -1.6, "secondary offering": -2.0,
    "atm offering": -2.2, "reverse split": -2.2, "halted": -2.0,
    "delisted": -3.0, "delisting": -2.8, "bankruptcy": -3.5,
    "bankrupt": -3.5, "chapter 11": -3.2, "insolvent": -3.2,
    "fraud": -3.4, "fraudulent": -3.4, "scam": -3.2, "ponzi": -3.4,
    "sec investigation": -2.8, "investigation": -1.8, "subpoena": -2.2,
    "lawsuit": -1.8, "class action": -2.0, "recall": -2.0,
    "layoffs": -1.6, "layoff": -1.6, "restructuring": -1.2,
    "going concern": -3.0, "default": -2.8, "impairment": -1.8,
    "writedown": -2.0, "write-down": -2.0, "insider selling": -1.8,
    "ceo resigns": -2.0, "cfo resigns": -2.4, "accounting issues": -2.8,
    "strong sell": -2.6, "price target cut": -2.2, "guidance miss": -2.4,
    # Base and participle forms, as above.
    "slump": -2.2, "slide": -1.6, "sink": -2.2, "tumble": -2.4,
    "slip": -1.4, "stumble": -1.8, "falter": -2.0, "lag": -1.2,
    "lags": -1.4, "lagged": -1.4, "deteriorate": -2.2, "decelerate": -1.8,
    "slumped": -2.2, "slid": -1.6, "sank": -2.2, "tumbled": -2.4,
    "missing": -1.8, "slowing": -1.6, "decelerating": -1.8,
    "slumping": -2.2, "sliding": -1.8, "sinking": -2.2, "tumbling": -2.4,
    "slipping": -1.6, "falling": -1.8, "dropping": -1.8, "sagging": -1.6,
    "underperforming": -2.2, "downgrading": -1.8, "cutting": -1.4,
    "contracting": -1.6, "deteriorating": -2.2, "faltering": -2.0,
    # Conviction against.
    "avoid": -1.8, "stay away": -2.0, "falling knife": -2.2,
    "value trap": -2.0, "dumpster fire": -2.8, "dead money": -2.0,
    "zombie": -1.8, "overhyped": -1.6,
}

# ---------------------------------------------------------------------------
# Market terms VADER reads as emotional but which are neutral in context,
# and finance senses that need overriding.
# ---------------------------------------------------------------------------
NEUTRALISED: dict[str, float] = {
    # Ordinary market vocabulary with no directional content.
    "volatility": 0.0, "volatile": -0.3, "position": 0.0, "positions": 0.0,
    "exposure": 0.0, "hedge": 0.0, "hedged": 0.2, "hedging": 0.0,
    "liquidity": 0.0, "volume": 0.0, "float": 0.0, "strike": 0.0,
    "expiry": 0.0, "expiration": 0.0, "assignment": 0.0, "premium": 0.3,
    "earnings": 0.0, "guidance": 0.0, "revenue": 0.0, "margin": 0.0,
    "valuation": 0.0, "multiple": 0.0, "basis": 0.0, "spread": 0.0,
    "flat": 0.0, "sideways": 0.0, "consolidating": 0.0, "range bound": 0.0,
    # Words whose everyday polarity misleads in markets.
    "secure": 0.3, "share": 0.0, "shares": 0.0, "stock": 0.0,
    "bond": 0.0, "bonds": 0.0, "interest": 0.0, "fund": 0.0,
    "funds": 0.0, "cash": 0.2, "debt": -0.5, "leverage": -0.3,
    "leveraged": -0.3, "swing": 0.0, "trade": 0.0, "trading": 0.0,
    "risk": -0.5, "risky": -0.8,
}

# Intensity modifiers specific to how these sources talk. Values are VADER
# booster increments, applied to the word that follows.
BOOSTERS: dict[str, float] = {
    "absolutely": 0.4, "literally": 0.3, "actually": 0.2, "straight up": 0.3,
    "fucking": 0.4, "fuckin": 0.4, "f-ing": 0.3, "freaking": 0.3,
    "massively": 0.4, "hard": 0.3, "heavily": 0.3, "aggressively": 0.3,
    "slightly": -0.3, "marginally": -0.3, "somewhat": -0.3, "kinda": -0.3,
    "barely": -0.4, "mildly": -0.3,
}


def build_lexicon_updates() -> dict[str, float]:
    """The full set of VADER lexicon overrides, in precedence order.

    Neutralisations are applied last so an explicitly neutral market term wins
    over a directional entry that happens to share the word.
    """
    updates: dict[str, float] = {}
    updates.update(BULLISH)
    updates.update(BEARISH)
    updates.update(NEUTRALISED)
    return updates


def load_lexicon_file(path: str | Path | None) -> dict[str, float]:
    """Merge a JSON override file over the built-in lexicon.

    Keeping tuning in a file means a bad word score is a config change, not a
    deploy, which matters when slang turns over as fast as it does on these
    sources.
    """
    base = build_lexicon_updates()
    if not path:
        return base

    file = Path(path)
    if not file.exists():
        log.debug("lexicon.no_override_file", path=str(file))
        return base

    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("lexicon.override_unreadable", path=str(file), error=str(exc))
        return base

    overrides = raw.get("terms", raw) if isinstance(raw, dict) else {}
    applied = 0
    for term, score in overrides.items():
        try:
            base[str(term).lower()] = float(score)
            applied += 1
        except (TypeError, ValueError):
            log.warning("lexicon.bad_override", term=term, value=score)

    log.info("lexicon.overrides_applied", path=str(file), terms=applied)
    return base


def export_lexicon(path: str | Path) -> int:
    """Write the built-in lexicon out as JSON, as a starting point for tuning."""
    updates = build_lexicon_updates()
    payload = {
        "_comment": "VADER lexicon overrides for finance text; scale is -4..+4.",
        "terms": dict(sorted(updates.items())),
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return len(updates)
