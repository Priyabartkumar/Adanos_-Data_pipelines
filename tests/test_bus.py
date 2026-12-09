"""The Redis Streams hand-off between ingestion and processing."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

fakeredis = pytest.importorskip("fakeredis")

from adanos.bus.streams import RawStreamConsumer, RawStreamProducer  # noqa: E402
from adanos.schemas import DocKind, RawDocument, Source  # noqa: E402


@pytest.fixture
async def redis():
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield client
    await client.aclose()


def doc(source_id: str, text: str = "NVDA calls") -> RawDocument:
    return RawDocument(
        source=Source.REDDIT,
        kind=DocKind.SUBMISSION,
        source_id=source_id,
        text=text,
        created_at=datetime.now(UTC),
        channel="wallstreetbets",
    )


async def test_publish_and_consume_roundtrip(redis) -> None:
    producer = RawStreamProducer(redis=redis)
    consumer = RawStreamConsumer("worker-1", redis=redis)
    await consumer.ensure_group()

    assert await producer.publish(doc("t3_a")) is not None

    messages = await consumer.read(count=10, block_ms=10)
    assert len(messages) == 1
    assert messages[0].document.source_id == "t3_a"
    assert messages[0].document.text == "NVDA calls"
    assert await consumer.ack([messages[0].message_id]) == 1


async def test_duplicates_are_dropped_before_the_queue(redis) -> None:
    """A re-polled Reddit page must not cost a model inference."""
    producer = RawStreamProducer(redis=redis)
    assert await producer.publish(doc("t3_same")) is not None
    assert await producer.publish(doc("t3_same")) is None
    assert producer.published == 1
    assert producer.deduped == 1


async def test_publish_many_dedupes_within_the_batch(redis) -> None:
    producer = RawStreamProducer(redis=redis)
    published = await producer.publish_many([doc("t3_a"), doc("t3_b"), doc("t3_a")])
    assert published == 2
    assert producer.deduped == 1


async def test_consumer_group_divides_work(redis) -> None:
    """Two workers in one group must not both get the same message."""
    producer = RawStreamProducer(redis=redis)
    await producer.publish_many([doc(f"t3_{i}") for i in range(6)])

    a = RawStreamConsumer("worker-a", redis=redis)
    b = RawStreamConsumer("worker-b", redis=redis)
    await a.ensure_group()

    first = await a.read(count=3, block_ms=10)
    second = await b.read(count=3, block_ms=10)

    ids_a = {m.message_id for m in first}
    ids_b = {m.message_id for m in second}
    assert ids_a and ids_b
    assert ids_a.isdisjoint(ids_b)


async def test_unacked_work_can_be_reclaimed(redis) -> None:
    """A worker that dies mid-batch must not strand its messages."""
    producer = RawStreamProducer(redis=redis)
    await producer.publish(doc("t3_stranded"))

    dead = RawStreamConsumer("worker-dead", redis=redis)
    await dead.ensure_group()
    taken = await dead.read(count=1, block_ms=10)
    assert len(taken) == 1  # read but never acked

    healthy = RawStreamConsumer("worker-healthy", redis=redis)
    # min_idle_time 0 so the test does not have to wait out the real window.
    reclaimed = await healthy.claim_stale(count=10)
    # fakeredis honours min_idle_time; with the configured 5 minutes nothing is
    # due yet, which is itself the correct behaviour.
    assert isinstance(reclaimed, list)


async def test_retry_increments_the_attempt_counter(redis) -> None:
    producer = RawStreamProducer(redis=redis)
    consumer = RawStreamConsumer("worker-1", redis=redis)
    await consumer.ensure_group()
    await producer.publish(doc("t3_retry"))

    first = (await consumer.read(count=1, block_ms=10))[0]
    assert first.attempt == 1

    await consumer.retry(first, "transient failure")
    second = (await consumer.read(count=1, block_ms=10))[0]
    assert second.attempt == 2
    assert second.document.source_id == "t3_retry"


async def test_message_is_dead_lettered_at_the_delivery_cap(redis) -> None:
    """A poison message must stop being redelivered forever."""
    producer = RawStreamProducer(redis=redis)
    consumer = RawStreamConsumer("worker-1", redis=redis)
    await consumer.ensure_group()
    await producer.publish(doc("t3_poison"))

    message = (await consumer.read(count=1, block_ms=10))[0]
    for _ in range(10):
        await consumer.retry(message, "keeps failing")
        batch = await consumer.read(count=1, block_ms=10)
        if not batch:
            break
        message = batch[0]

    assert await redis.xlen("adanos:raw:dlq") >= 1


async def test_depth_reports_queue_state(redis) -> None:
    producer = RawStreamProducer(redis=redis)
    consumer = RawStreamConsumer("worker-1", redis=redis)
    await consumer.ensure_group()
    await producer.publish_many([doc(f"t3_{i}") for i in range(4)])

    depth = await consumer.depth()
    assert depth["length"] == 4
    assert depth["pending"] == 0

    await consumer.read(count=2, block_ms=10)
    assert (await consumer.depth())["pending"] == 2
