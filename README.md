# Adanos sentiment pipeline

Turns posts from Reddit, X, financial news and Polymarket into **one sentiment
signal per ticker**, from ingestion through to the API response.

```
 ┌──────────── 1 INGESTION ─────────────┐
 │ reddit   asyncpraw, 80 subreddits    │
 │ x        cashtag search / stream     │──┐
 │ news     75 RSS feeds + NewsAPI      │  │  token bucket · retries · cursors
 │ polymarket  Gamma + CLOB             │  │
 └──────────────────────────────────────┘  │
                                           ▼
                            Redis Streams (consumer group)
                                           │
                                           ▼
 ┌──────────── 2 RESOLUTION ────────────┐  ┌──────────── 3 SCORING ───────────┐
 │ $AAPL        regex                   │  │ social  VADER + Twitter-RoBERTa  │
 │ "Apple"      Aho-Corasick trie       │─▶│ news    FinBERT / own model      │
 │ context check decides the match      │  │ market  implied probability      │
 └──────────────────────────────────────┘  └──────────────────────────────────┘
                                                            │
                                                            ▼
 ┌──────────── 4 AGGREGATION & API ─────────────────────────────────────────┐
 │ mentions (TimescaleDB hypertable) → weighted rollup → signals            │
 │ FastAPI + Redis cache   GET /sentiment/NVDA → {"sentiment": +0.64, ...}  │
 └──────────────────────────────────────────────────────────────────────────┘
```

## See it work without any infrastructure

```bash
pip install -r requirements.txt fakeredis
python scripts/demo_pipeline.py --no-transformers
```

This runs the real code path — collector output, Redis Streams, resolution,
scoring, weighting, aggregation — against an in-memory Redis, and prints what
each stage did. Drop `--no-transformers` to use the actual models (~500 MB on
first run).

## Run it for real

```bash
cp .env.example .env          # add Reddit / X credentials
docker compose up -d timescale redis
docker compose run --rm migrate          # schema + ticker universe
docker compose up -d collectors worker api
curl localhost:8000/sentiment/NVDA
```

Or without Docker:

```bash
python -m adanos migrate
python -m adanos load-tickers
python -m adanos collect      &   # stage 1
python -m adanos work         &   # stages 2-4
python -m adanos serve            # the API
```

---

## 1. Ingestion

Four async collectors, each on its own task, supervised so one source going down
cannot stop the others.

**Reliability.** Every outbound request passes through `BaseCollector.guarded`,
which takes a token from the source's bucket and wraps the call in the retry
policy. Rate limiting and backoff therefore cannot be forgotten at a call site.

| Concern | Where | How |
|---|---|---|
| Rate limits | `collectors/rate_limiter.py` | Token bucket per source; `DistributedTokenBucket` shares one quota across replicas via a Lua script so two workers cannot both spend the last token |
| Retries | `collectors/retry.py` | Tenacity with exponential backoff + jitter. 429/5xx retried, 4xx not — a 401 fails identically next time. `Retry-After` is honoured exactly and drains the bucket |
| Backfills | `collectors/cursors.py` | Separate forward (`last_seen_at`) and backward (`backfill_until`) watermarks per `(source, channel)`, so a backfill runs beside live ingestion without either resetting the other. Resumable: persisted after every page |
| Queueing | `bus/streams.py` | Redis Streams with a consumer group. Ingestion never blocks on scoring; a worker crash replays its batch rather than losing it |

**Per source.** Reddit reads `new` plus comment trees, one channel per subreddit.
X batches 20 cashtags into one OR-query and resumes on `since_id`; a filtered
stream mode is available for lower latency. News polls 75 feeds concurrently,
honouring ETag/Last-Modified so an unchanged feed costs a 304. Polymarket reads
Gamma for markets and CLOB for midpoints.

**Deduplication happens before the queue.** A re-polled page costs a `SETNX`,
not a model inference — which matters because sources re-serve overlapping pages
constantly.

**Backfill reach** is bounded by the sources, not the code: Reddit listings stop
near 1000 items, X recent search covers 7 days, RSS has no history at all. The
collectors walk as far back as each source allows and then report the backfill
complete rather than looping.

## 2. Entity and context resolution

**A name match never counts alone.**

Candidates are found in three passes of descending trust: `$AAPL` by regex, then
company names via an Aho-Corasick automaton (one pass over the text regardless of
universe size), then bare upper-case symbols. Overlaps resolve to the longest,
most-trusted match, so "Beyond Meat" beats "Beyond", and repeated mentions of one
ticker collapse to one.

Each candidate then goes through `resolution/context.py`, which stops at the
first decisive layer:

1. **A cashtag is its own evidence.** Someone typed a dollar sign.
2. **Wrong-sense words reject outright.** "ate", "pie", "orchard" near *Apple*;
   "rainforest" near *Amazon*; "embassy" near *Visa*. Matched on word boundaries
   — substring matching made "b**eat** estimates" look like a recipe.
3. **Financial context accumulates weight.** Generic vocabulary ("earnings",
   "price target") within a window of the match, plus the ticker's own terms
   ("iphone", "tim cook") anywhere in the document, since a name in paragraph one
   disambiguates a mention in paragraph three.
4. **Zero-shot NLI** for matches that are ambiguous *and* undecided. Off by
   default: one inference per uncertain match.

Two rules do most of the work:

- **An ambiguous name needs evidence from the text.** A finance subreddit raises
  a match's score but cannot carry one alone — otherwise "bought new Crocs, so
  comfy" in r/stocks becomes a CROX mention.
- **Curated sources are structural evidence.** A news feed publishes nothing but
  finance and a Polymarket business market is a market, so there the source
  substitutes for vocabulary. Reddit and X carry everything, so they do not.

Ambiguity is marked both in `data/tickers.csv` and by curated lists, so a fresh
exchange dump is safe to load. The test is whether a reader would meet the word
in a sentence unrelated to markets — which is why *Apple* and *Gap* are flagged
and *Nvidia* and *Palantir* are not; flagging a distinctive coined name only
loses real mentions.

```bash
python -m adanos resolve "I ate an apple for lunch" --explain
python -m adanos resolve "Apple beat estimates and raised guidance" --explain
```

## 3. Hybrid sentiment scoring

Routed by source, because the sources are different kinds of language.

**Social (Reddit, X): VADER + Twitter-RoBERTa, weighted.** RoBERTa reads sentence
structure, negation and sarcasm; VADER reads the conventions of these sources —
emoji, caps, and the slang its finance lexicon was tuned for. Each covers the
other's blind spot. Three adjustments to the plain weighted mean:

- **Agreement scaling.** When the models disagree on sign the result is damped.
  Disagreement means the text is genuinely unclear, and a confident number there
  is worse than a hedged one.
- **Domain weighting.** On posts dense in lexicon terms, weight shifts toward
  VADER. "NVDA is going to crush earnings" is bullish and RoBERTa reads "crush"
  as violence; only the finance lexicon knows better. Without this the custom
  lexicon is outvoted by a model that has never seen the vocabulary.
- **Reweighting on failure.** If the transformer cannot load, VADER takes the
  full weight and the model name records it, rather than every score silently
  halving.

**News: a financial transformer.** FinBERT by default; the slot is a config
value (`ADANOS_SENTIMENT__NEWS_MODEL`) so a fine-tuned checkpoint is a deploy,
not a code change. The headline alone is scored, not headline plus summary — the
summary dilutes the tone the model reads well, and the headline is what the
market reacts to.

**Polymarket: the price is the opinion.** A market at 0.84 on "Will NVDA beat Q4
estimates?" is an 84 %-confident bullish statement, and no text model reading the
question recovers that. So probability is centred on 0.5, scaled to ±1, and
signed by whether a "Yes" is good or bad for the asset. Thin markets are damped —
0.95 on $150 of volume is one person's opinion. Questions whose wording gives no
direction fall back to text scoring.

**The lexicon** (`sentiment/lexicon.py`) covers ~450 terms: positions (`calls`,
`puts`, `leaps`), outcomes (`moon`, `rug pull`, `bagholder`, `tendies`),
fundamentals (`beat and raise`, `guidance cut`, `dilution`), and base *and*
participle forms, because VADER's own lexicon gets "crush" and "crushing"
backwards in a market context. It also **neutralises** market vocabulary VADER
reads as emotional — `volatility`, `position`, `exposure`, `hedge` are not
opinions. Tuning lives in a JSON file so a bad word score is a config change:

```bash
python -m adanos export-lexicon --out data/finance_lexicon.json
python -m adanos score "NVDA calls printing, diamond hands"
```

Three-class model output is collapsed to `p(pos) − p(neg)`, **except** when
neutral is the model's own top class, where the magnitude is scaled by the
neutral mass. Otherwise "the market is closed today" (neutral 0.53 / negative
0.44) would be stored as a firmly bearish mention.

## 4. Aggregation and the API

**Weighting.** A plain average is the wrong number: a wire headline and a
one-word reply from a three-follower account are not the same evidence. Each
mention carries `source_credibility × engagement × match_confidence × quality`:

- Engagement is **logarithmic** — 10,000 upvotes is maybe 4× the signal of 10,
  not 1,000×, and compression is what stops one viral post setting the signal.
- Match confidence carries stage 2's uncertainty forward instead of discarding it.
- Quality penalties are **per source**: a Reddit post with no author was deleted,
  while wire copy with no byline is normal. Applying that penalty everywhere
  inverted the credibility ordering and handed news the lowest weight of all.

Recency decay is applied at **read** time, not write time, because the same
stored mention needs different decay in a 5-minute window than in a 1-day one.

**Storage.** TimescaleDB hypertables: `raw_documents` (so a model change can be
replayed without re-hitting source APIs — impossible past X and Reddit retention),
`mentions` (one row per document × ticker), and `signals` (the rollup). Writes are
bulk idempotent upserts, so a replayed batch is harmless. Plain Postgres also
works — Timescale-only statements are skipped with a warning.

**Reads are two-tier.** Precomputed `signals` rows when a bucket has been rolled
up; a bounded live query off `mentions` when it has not, so the newest number is
never stale. Every read endpoint sits behind a short-TTL Redis cache that falls
through to the database on a miss or a Redis outage — the cache is an
optimisation, never a dependency.

| Endpoint | Purpose |
|---|---|
| `GET /sentiment/{ticker}` | **The signal.** `window=5m\|15m\|1h\|4h\|1d\|7d` |
| `GET /sentiment?tickers=AAPL,NVDA` | A watchlist in one request and one query |
| `GET /sentiment/{ticker}/history` | Time series for charting |
| `GET /movers` | Strongest sentiment now, by `\|sentiment\| × log(mentions)` |
| `GET /mentions/{ticker}` | The individual mentions behind a signal (uncached, for audit) |
| `GET /health` · `GET /stats` | Dependencies, queue depth, throughput |

The response reports its own reliability: `raw_sentiment` shows what an unweighted
average would have said, `concentration` flags a signal carried by one source, and
`confident` is false below the mention floor — the number is still returned, just
not silently trusted.

---

## Layout

```
adanos/
  config.py  schemas.py  db.py  cli.py     settings · stage contracts · SQL · CLI
  bus/streams.py                           Redis Streams producer/consumer
  collectors/  base rate_limiter retry cursors
               reddit x news polymarket runner
  resolution/  universe extractor context resolver
  sentiment/   lexicon vader_scorer transformer_scorer hybrid engine
  aggregation/ weights writer aggregator
  pipeline/worker.py                       queue → resolve → score → store
  api/         main models cache
data/   tickers.csv (143) · subreddits.txt (80) · news_feeds.txt (75)
sql/    001_schema.sql
tests/  175 tests, no external services needed
```

## Scaling and operations

The three processes are separate because they bottleneck differently: collectors
are I/O bound and scale with sources, the worker is CPU bound and scales with
cores, the API scales with requests.

**Throughput comes from batching.** The worker scores a whole batch in one
forward pass, and only documents that matched a ticker are scored at all — most
of the firehose mentions nothing, and skipping those is most of why it keeps up.
Resolution and scoring run in a thread, because a forward pass on the event loop
would stall the Redis reads.

**Scale out** by starting more workers with distinct names; the consumer group
divides the stream. Several workers in one process share one loaded copy of the
models, which beats separate processes each holding their own.

**Watch** `adanos queue` for consumer lag, and the `worker.stats` log line for
`ms_resolve` / `ms_score` / `ms_write` to see which stage is the constraint.
`resolver.stats` reports match rate and rejection reasons — the stage whose
quality is hardest to eyeball and easiest to regress.

## Known limitations

- **Sarcasm.** "great, another -20 % day, love it here" scores bullish. Both
  models get it wrong and the lexicon cannot help. Needs a fine-tune on labelled
  in-domain data — the same work as replacing FinBERT with our own model.
- **One sentiment per document.** Every ticker in a post shares the post's score.
  Right for "NVDA and AMD both ripping", wrong for "long NVDA, short INTC". The
  schema already stores each match's span, so per-clause attribution is the next
  step and needs no migration.
- **Ambiguity lists are curated.** `AMBIGUOUS_NAMES` and the CSV flags are
  hand-maintained; a new listing with an everyday-word name needs flagging. The
  zero-shot layer exists to cover this and is off by default on cost.
- **Polymarket question direction is keyword-based.** It reads the first
  directional phrase in the question. Unusual wordings fall back to text scoring
  rather than guessing.
- **The SQL in `writer.py` and `aggregator.py` has not been run against a live
  Postgres** in this environment (no server available); it is covered only by the
  statement-splitter tests. Run `python -m adanos migrate` against a real
  instance before trusting the rollup numbers.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

No Postgres, Redis or model download required: the queue is `fakeredis`, the
cursor store has an in-memory implementation, and transformers are disabled so
the fallback paths are exercised too. The resolution and sentiment suites are
mostly behavioural — the Apple-the-fruit cases, the credibility ordering, the
disagreement damping — because those are the regressions that silently corrupt
the dataset rather than crash.
