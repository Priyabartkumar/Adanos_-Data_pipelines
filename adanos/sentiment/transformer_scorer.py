"""Transformer scorers: Twitter-RoBERTa for social, FinBERT for news.

Both are three-class sequence classifiers, so one implementation covers them;
they differ only in weights, label order, and the text they expect. The class
below reads the label order out of the model's own config rather than assuming
it, because `cardiffnlp` ships LABEL_0/1/2 and `ProsusAI/finbert` ships named
labels in a different order, and guessing wrong silently inverts every score.

A three-class distribution is collapsed to one signed number as
`p(positive) - p(negative)`, which keeps the magnitude meaningful: a confident
positive lands near +1, a 50/50 split lands near 0, and that is what the
aggregator needs to average.

That difference alone is not quite enough, though. "The market is closed today"
comes back as neutral 0.53 / negative 0.44 / positive 0.04 — the model's own call
is *neutral*, but the raw difference is -0.40, which would be stored as a firmly
bearish mention. So when neutral is the model's top class, the magnitude is
scaled down by the neutral mass: the number then says what the model actually
said. Scores where a directional class wins are left alone.
"""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Any

from adanos.config import SentimentConfig
from adanos.logging_setup import get_logger
from adanos.schemas import SentimentScore
from adanos.sentiment.vader_scorer import label_for

log = get_logger(__name__)

# Label strings each family uses for the three classes, lowercased.
_POSITIVE_LABELS = frozenset({"positive", "pos", "bullish", "label_2"})
_NEGATIVE_LABELS = frozenset({"negative", "neg", "bearish", "label_0"})
_NEUTRAL_LABELS = frozenset({"neutral", "neu", "label_1"})


class TransformerScorer:
    """A three-class sentiment transformer behind a uniform interface.

    Loading is lazy and guarded: a model that cannot be downloaded must not stop
    the pipeline, because VADER can carry social scoring alone and the ensemble
    is written to reweight when a component is missing.
    """

    def __init__(
        self,
        model_name: str,
        cfg: SentimentConfig | None = None,
        label: str | None = None,
    ) -> None:
        from adanos.config import get_settings

        self._cfg = cfg or get_settings().sentiment
        self.model_name = model_name
        self.name = label or model_name.split("/")[-1]
        self._pipeline: Any | None = None
        self._index_map: dict[int, str] | None = None
        self._load_failed = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading

    @property
    def available(self) -> bool:
        """True when the model is loaded or can still be attempted."""
        return not self._load_failed

    def _ensure_loaded(self) -> bool:
        if self._pipeline is not None:
            return True
        if self._load_failed or not self._cfg.enable_transformers:
            return False
        # Several worker threads can hit a cold scorer at once.
        with self._lock:
            if self._pipeline is not None:
                return True
            if self._load_failed:
                return False
            loaded = _load_pipeline(self.model_name, self._cfg.device, self._cfg.max_length)
            if loaded is None:
                self._load_failed = True
                return False
            self._pipeline, self._index_map = loaded
            log.info(
                "transformer.ready",
                model=self.model_name,
                device=self._cfg.device,
                labels=self._index_map,
            )
            return True

    # ------------------------------------------------------------------ scoring

    def score(self, text: str) -> SentimentScore | None:
        """Score one text. None when the model is unavailable."""
        results = self.score_batch([text])
        return results[0] if results else None

    def score_batch(self, texts: list[str]) -> list[SentimentScore | None]:
        """Score a batch. Batching is where this model earns its cost."""
        if not texts:
            return []
        if not self._ensure_loaded():
            return [None] * len(texts)

        # Empty strings would come back as confident neutral; short-circuit them.
        indexed = [(i, t.strip()) for i, t in enumerate(texts)]
        payload = [(i, t) for i, t in indexed if t]
        out: list[SentimentScore | None] = [
            SentimentScore(compound=0.0, neutral=1.0, model_name=self.name)
            if not t
            else None
            for _, t in indexed
        ]
        if not payload:
            return out

        try:
            raw = self._pipeline(  # type: ignore[misc]
                [t for _, t in payload],
                batch_size=self._cfg.batch_size,
                truncation=True,
                max_length=self._cfg.max_length,
                top_k=None,
            )
        except Exception as exc:  # noqa: BLE001 - fall back rather than drop a batch
            log.error("transformer.score_failed", model=self.model_name, error=str(exc))
            return [None] * len(texts)

        for (position, _), distribution in zip(payload, raw, strict=True):
            out[position] = self._to_score(distribution)
        return out

    def _to_score(self, distribution: Any) -> SentimentScore:
        """Collapse a label distribution into a signed compound score."""
        # `top_k=None` gives a list of {label, score} per input.
        if isinstance(distribution, dict):
            distribution = [distribution]

        probabilities = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
        for item in distribution:
            label = str(item.get("label", "")).lower()
            score = float(item.get("score", 0.0))
            bucket = self._bucket_for(label)
            if bucket:
                probabilities[bucket] += score

        total = sum(probabilities.values())
        if total > 0:
            probabilities = {k: v / total for k, v in probabilities.items()}

        compound = probabilities["positive"] - probabilities["negative"]

        # If the model's own top class is neutral, do not report a strong
        # direction just because the two tails are lopsided.
        if probabilities["neutral"] >= max(probabilities["positive"], probabilities["negative"]):
            compound *= 1.0 - probabilities["neutral"]

        return SentimentScore(
            compound=max(-1.0, min(1.0, compound)),
            positive=probabilities["positive"],
            negative=probabilities["negative"],
            neutral=probabilities["neutral"],
            label=label_for(compound, self._cfg.neutral_band),
            model_name=self.name,
        )

    def _bucket_for(self, label: str) -> str | None:
        """Map a model's label onto positive/negative/neutral.

        The id2label map read at load time wins, because LABEL_0 means different
        classes in different checkpoints.
        """
        if self._index_map:
            for index, name in self._index_map.items():
                if label == name.lower() or label == f"label_{index}":
                    resolved = name.lower()
                    if resolved in _POSITIVE_LABELS:
                        return "positive"
                    if resolved in _NEGATIVE_LABELS:
                        return "negative"
                    if resolved in _NEUTRAL_LABELS:
                        return "neutral"
        if label in _POSITIVE_LABELS:
            return "positive"
        if label in _NEGATIVE_LABELS:
            return "negative"
        if label in _NEUTRAL_LABELS:
            return "neutral"
        log.warning("transformer.unknown_label", model=self.model_name, label=label)
        return None


@lru_cache(maxsize=4)
def _load_pipeline(
    model_name: str, device: str, max_length: int
) -> tuple[Any, dict[int, str]] | None:
    """Build a text-classification pipeline, or None if it cannot be loaded."""
    try:
        import torch
        from transformers import (
            AutoConfig,
            AutoModelForSequenceClassification,
            AutoTokenizer,
            pipeline,
        )
    except ImportError as exc:
        log.warning("transformer.deps_missing", model=model_name, error=str(exc))
        return None

    try:
        config = AutoConfig.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=max_length)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()

        device_index = _resolve_device(device, torch)
        classifier = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device_index,
            # Returning every class is what makes the compound score meaningful.
            top_k=None,
        )
        index_map = {int(k): str(v) for k, v in (config.id2label or {}).items()}
        return classifier, index_map
    except Exception as exc:  # noqa: BLE001 - offline, no disk, no network: all survivable
        log.warning("transformer.load_failed", model=model_name, error=str(exc))
        return None


def _resolve_device(device: str, torch: Any) -> int | str:
    """Map a config string onto what the pipeline wants."""
    if device == "cuda" and torch.cuda.is_available():
        return 0
    if device == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    if device not in ("cpu", "cuda", "mps"):
        log.warning("transformer.unknown_device", device=device, fallback="cpu")
    return -1


class SocialTransformerScorer(TransformerScorer):
    """Twitter-RoBERTa: trained on tweets, so it reads informal social text."""

    def __init__(self, cfg: SentimentConfig | None = None) -> None:
        from adanos.config import get_settings

        resolved = cfg or get_settings().sentiment
        super().__init__(resolved.social_model, resolved, label="twitter-roberta")


class NewsTransformerScorer(TransformerScorer):
    """FinBERT: trained on financial text, so it reads institutional tone.

    This is the "our own model" slot: swapping in a fine-tuned checkpoint is a
    config change (`ADANOS_SENTIMENT__NEWS_MODEL`), not a code change.
    """

    def __init__(self, cfg: SentimentConfig | None = None) -> None:
        from adanos.config import get_settings

        resolved = cfg or get_settings().sentiment
        super().__init__(resolved.news_model, resolved, label="finbert")
