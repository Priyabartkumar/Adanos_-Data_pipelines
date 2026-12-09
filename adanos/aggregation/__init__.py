"""Aggregation: weighting mentions and rolling them into per-ticker signals."""

from adanos.aggregation.aggregator import BUCKETS, SignalAggregator
from adanos.aggregation.weights import MentionWeigher, recency_decay
from adanos.aggregation.writer import MentionWriter

__all__ = ["BUCKETS", "MentionWeigher", "MentionWriter", "SignalAggregator", "recency_decay"]
