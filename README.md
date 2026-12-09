# Adanos sentiment pipeline

Takes posts from Reddit, X, financial news and Polymarket and turns them into
**one sentiment signal per ticker**, from ingestion all the way to the API
response.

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

That runs the real code path (collector output, Redis Streams, resolution,
scoring, weighting, aggregation) against an in-memory Redis, printing what each
stage did along the way. Drop `--no-transformers` to run the actual models,
which pull down about 500 MB the first time.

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

Four async collectors, each on its own task, supervised so that one source
going down can't take the others with it.

**Reliability.** Every outbound request goes through `BaseCollector.guarded`,
which takes a token from that source's bucket and wraps the call in the retry
policy. Rate limiting and backoff therefore can't be forgotten at some
individual call site.

| Concern | Where | How |
|---|---|---|
| Rate limits | `collectors/rate_limiter.py` | Token bucket per source; `DistributedTokenBucket` shares one quota across replicas via a Lua script so two workers cannot both spend the last token |
| Retries | `collectors/retry.py` | Tenacity with exponential backoff + jitter. 429/5xx retried, 4xx not, since a 401 will fail identically next time. `Retry-After` is honoured exactly and drains the bucket |
| Backfills | `collectors/cursors.py` | Separate forward (`last_seen_at`) and backward (`backfill_until`) watermarks per `(source, channel)`, so a backfill runs beside live ingestion without either resetting the other. Resumable: persisted after every page |
| Queueing | `bus/streams.py` | Redis Streams with a consumer group. Ingestion never blocks on scoring; a worker crash replays its batch rather than losing it |

**Per source.** Reddit reads `new` plus the comment trees, one channel per
subreddit. X packs 20 cashtags into a single OR-query and resumes from
`since_id`; there's a filtered stream mode as well when latency matters more.
News polls all 75 feeds concurrently and honours ETag/Last-Modified, so an
unchanged feed costs nothing but a 304. Polymarket pulls markets from Gamma and
midpoints from CLOB.

**Deduplication happens before the queue.** A re-polled page costs a `SETNX`
instead of a model inference. That matters more than it sounds, because sources
re-serve overlapping pages constantly.

**Backfill reach** is bounded by the sources themselves rather than by my code.
Reddit listings run out near 1000 items, X recent search only covers 7 days,
and RSS has no history at all. The collectors walk back as far as each source
permits, then report the backfill complete instead of looping forever.

## 2. Entity and context resolution

**A name match never counts on its own.**

Candidates come from three passes in descending order of trust: `$AAPL` by
regex, then company names through an Aho-Corasick automaton (a single pass over
the text no matter how large the universe gets), then bare upper-case symbols.
Where matches overlap, the longest and most trusted one wins, so "Beyond Meat"
beats "Beyond". Repeated mentions of the same ticker collapse into one.

Every candidate then goes through `resolution/context.py`, which stops at the
first layer able to decide:

1. **A cashtag is its own evidence.** Someone typed a dollar sign.
2. **Wrong-sense words reject outright.** "ate", "pie", "orchard" near *Apple*;
   "rainforest" near *Amazon*; "embassy" near *Visa*. These match on word
   boundaries. Substring matching used to make "b**eat** estimates" look like a
   recipe.
3. **Financial context accumulates weight.** Generic vocabulary ("earnings",
   "price target") inside a window around the match, plus the ticker's own terms
   ("iphone", "tim cook") anywhere in the document, since a name in paragraph
   one disambiguates a mention in paragraph three.
4. **Zero-shot NLI** for matches that are both ambiguous *and* still undecided.
   Off by default, as it costs one inference per uncertain match.

Two rules end up doing most of the work:

- **An ambiguous name needs evidence from the text itself.** A finance subreddit
  lifts a match's score but can't carry it alone. Otherwise "bought new Crocs,
  so comfy" in r/stocks becomes a CROX mention.
- **Curated sources count as structural evidence.** A news feed publishes
  nothing but finance, and a Polymarket business market is by definition a
  market, so there the source stands in for vocabulary. Reddit and X carry
  everything, so they don't get that benefit.

I mark ambiguity both in `data/tickers.csv` and in curated lists, which keeps a
fresh exchange dump safe to load. My test for flagging a name is whether a
reader would run into the word in a sentence that has nothing to do with
markets. That's why *Apple* and *Gap* are flagged while *Nvidia* and *Palantir*
aren't; flagging a distinctive coined name only loses real mentions.

```bash
python -m adanos resolve "I ate an apple for lunch" --explain
python -m adanos resolve "Apple beat estimates and raised guidance" --explain
```

## 3. Hybrid sentiment scoring

Scoring is routed by source, because the sources are genuinely different kinds
of language.

**Social (Reddit, X): VADER + Twitter-RoBERTa, weighted.** RoBERTa handles
sentence structure, negation and sarcasm. VADER handles the conventions of these
platforms: emoji, caps, and the slang I tuned its finance lexicon for. Each one
covers the other's blind spot. I made three adjustments to the plain weighted
mean:

- **Agreement scaling.** When the models disagree on sign, the result is damped.
  Disagreement usually means the text really is unclear, and a confident number
  there is worse than a hedged one.
- **Domain weighting.** On posts thick with lexicon terms, weight shifts toward
  VADER. "NVDA is going to crush earnings" is bullish, but RoBERTa reads "crush"
  as violence; only the finance lexicon knows better. Without this, my custom
  lexicon just gets outvoted by a model that has never seen the vocabulary.
- **Reweighting on failure.** If the transformer won't load, VADER takes the full
  weight and the model name records that it happened, instead of every score
  quietly halving.

**News: a financial transformer.** FinBERT by default. The slot is a config
value (`ADANOS_SENTIMENT__NEWS_MODEL`), so swapping in a fine-tuned checkpoint
is a deploy rather than a code change. I score the headline on its own, not
headline plus summary: the summary dilutes the tone the model reads well, and
the headline is what the market actually reacts to.

**Polymarket: the price is the opinion.** A market sitting at 0.84 on "Will NVDA
beat Q4 estimates?" is an 84 %-confident bullish statement, and no text model
reading that question is going to recover it. So I centre the probability on
0.5, scale it to ±1, and sign it by whether a "Yes" is good or bad for the
asset. Thin markets get damped, since 0.95 on $150 of volume is one person's
opinion. Questions whose wording gives no direction fall back to text scoring.

**The lexicon** (`sentiment/lexicon.py`) covers roughly 450 terms: positions
(`calls`, `puts`, `leaps`), outcomes (`moon`, `rug pull`, `bagholder`,
`tendies`), fundamentals (`beat and raise`, `guidance cut`, `dilution`), and
both base *and* participle forms, because VADER's own lexicon gets "crush" and
"crushing" backwards in a market context. It also **neutralises** the market
vocabulary VADER reads as emotional: `volatility`, `position`, `exposure` and
`hedge` are not opinions. Tuning lives in a JSON file, so a bad word score is a
config change:

```bash
python -m adanos export-lexicon --out data/finance_lexicon.json
python -m adanos score "NVDA calls printing, diamond hands"
```

Three-class model output collapses to `p(pos) − p(neg)`, **except** when neutral
is the model's own top class; there the magnitude is scaled by the neutral mass.
Without that exception, "the market is closed today" (neutral 0.53 / negative
0.44) would land in the database as a firmly bearish mention.

## 4. Aggregation and the API

**Weighting.** A plain average is simply the wrong number: a wire headline and a
one-word reply from a three-follower account are not the same evidence. So every
mention carries `source_credibility × engagement × match_confidence × quality`:

- Engagement is **logarithmic**. 10,000 upvotes is maybe 4× the signal of 10,
  not 1,000×, and that compression is what keeps one viral post from setting the
  signal.
- Match confidence carries stage 2's uncertainty forward instead of throwing it
  away.
- Quality penalties are **per source**. A Reddit post with no author was
  deleted, while wire copy with no byline is perfectly normal. Applying that
  penalty everywhere inverted my credibility ordering and handed news the lowest
  weight of all.

Recency decay happens at **read** time rather than write time, because the same
stored mention needs different decay in a 5-minute window than in a 1-day one.

**Storage.** TimescaleDB hypertables: `raw_documents` (so a model change can be
replayed without hitting the source APIs again, which is impossible once X and
Reddit retention has passed), `mentions` (one row per document × ticker), and
`signals` (the rollup). Writes are bulk idempotent upserts, so replaying a batch
does no harm. Plain Postgres works too; Timescale-only statements are skipped
with a warning.

**Reads are two-tier.** Precomputed `signals` rows when a bucket has already
been rolled up, and a bounded live query off `mentions` when it hasn't, so the
newest number is never stale. Every read endpoint sits behind a short-TTL Redis
cache that falls through to the database on a miss or during a Redis outage. The
cache is an optimisation, never a dependency.

| Endpoint | Purpose |
|---|---|
| `GET /sentiment/{ticker}` | **The signal.** `window=5m\|15m\|1h\|4h\|1d\|7d` |
| `GET /sentiment?tickers=AAPL,NVDA` | A watchlist in one request and one query |
| `GET /sentiment/{ticker}/history` | Time series for charting |
| `GET /movers` | Strongest sentiment now, by `\|sentiment\| × log(mentions)` |
| `GET /mentions/{ticker}` | The individual mentions behind a signal (uncached, for audit) |
| `GET /health` · `GET /stats` | Dependencies, queue depth, throughput |

The response reports its own reliability. `raw_sentiment` shows what an
unweighted average would have said, `concentration` flags a signal carried by a
single source, and `confident` goes false below the mention floor. The number
still comes back; it just shouldn't be trusted silently.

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
tests/  208 tests, no external services needed
```

## Scaling and operations

I kept the three processes separate because they bottleneck differently:
collectors are I/O bound and scale with sources, the worker is CPU bound and
scales with cores, and the API scales with requests.

**Throughput comes from batching.** The worker scores an entire batch in one
forward pass, and only documents that actually matched a ticker get scored at
all. Most of the firehose mentions nothing, and skipping that is most of the
reason this keeps up. Resolution and scoring run in a thread, since a forward
pass on the event loop would stall the Redis reads.

**Scale out** by starting more workers with distinct names; the consumer group
divides the stream between them. Several workers inside one process share a
single loaded copy of the models, which beats separate processes each holding
their own.

**Watch** `adanos queue` for consumer lag, and the `worker.stats` log line for
`ms_resolve` / `ms_score` / `ms_write` to see which stage is the constraint.
`resolver.stats` reports match rate and rejection reasons. That's the stage
whose quality is hardest to eyeball and easiest to regress.

## Known limitations

- **Sarcasm.** "great, another -20 % day, love it here" scores bullish. Both
  models get it wrong and the lexicon can't help. This needs a fine-tune on
  labelled in-domain data, the same work as replacing FinBERT with my own model.
- **One sentiment per document.** Every ticker in a post shares that post's
  score. Right for "NVDA and AMD both ripping", wrong for "long NVDA, short
  INTC". The schema already stores each match's span, so per-clause attribution
  is the next step and needs no migration.
- **Ambiguity lists are curated.** `AMBIGUOUS_NAMES` and the CSV flags are
  hand-maintained, so a new listing with an everyday-word name needs flagging.
  The zero-shot layer exists to cover this and is off by default on cost.
- **Polymarket question direction is keyword-based.** It reads the first
  directional phrase in the question. Unusual wordings fall back to text scoring
  rather than guessing.
- **The SQL in `writer.py` and `aggregator.py` has not been run against a live
  Postgres** in this environment, since no server was available; it is covered
  only by the statement-splitter tests. Run `python -m adanos migrate` against a
  real instance before trusting the rollup numbers.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

No Postgres, Redis or model download needed: the queue is `fakeredis`, the
cursor store has an in-memory implementation, and transformers are disabled so
the fallback paths get exercised too. The resolution and sentiment suites are
mostly behavioural (the Apple-the-fruit cases, the credibility ordering, the
disagreement damping) because those are the regressions that silently corrupt
the dataset instead of crashing.
