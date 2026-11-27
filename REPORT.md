# Retrieval Degradation Under Concurrent Write Load in Streaming RAG Systems

**AMS 560.01 / CSE 542.01 Big Data Systems, Algorithms and Networks, Fall 2026 · Group 4**
Sanskruti Deshmukh, Prerana Somani, Sanket Bendale, Dev Shah, Atharva Khadilkar

## Abstract

Retrieval-augmented generation (RAG) systems increasingly ingest documents continuously: a streaming job embeds
new text and writes it into a vector index while users query that same index. Whether this overlap harms retrieval
has been an open question. Prior work measures index recall under updates, but not retrieval and answer quality
during the moment a write is in flight. We built an open-source streaming RAG system (Wikipedia → Kafka → Spark
Structured Streaming → Chroma/HNSW → Ollama) and a measurement harness that separates indexing delay from true
retrieval degradation. Across 248 runs and 282,267 scored queries, concurrent writes reduced recall@10 by
at most **0.07 points** (95% upper bound, 69 pooled runs). The result held across write rates up to the store's
throughput ceiling, index sizes up to 200k vectors, server and embedded deployment, a second HNSW implementation and
the real Spark pipeline. It extended to LLM answer accuracy (change +0.005, 95% CI [−0.025, +0.035]). The measurable
costs of concurrency are elsewhere: tail latency (p95 up to 10–100× during writes) and reads of half-committed
micro-batches (11–19% of queries that overlap a Spark commit). We show that pacing writes removes most of the latency
cost (≈4.5× lower p95) at no throughput loss, while locking and snapshot isolation remove half-committed reads at a
3–19× latency cost.

## 1. Introduction and contributions

**The problem.** Classic RAG [1] retrieves from an index that is built once and then queried. Production systems are
moving to *streaming* RAG, where new documents (news, edits, tickets, logs) are embedded and indexed continuously so
answers reflect fresh information. In such a system, indexing and querying happen at the same time: while a Spark
micro-batch inserts thousands of vectors into an HNSW graph [2], user queries traverse the same graph. If a query can
miss an already-acknowledged document, see a partially updated graph, or return inconsistent neighbours, then the LLM
answers from incomplete context, and a system built for freshness becomes less accurate precisely when new data
arrives.

**Why it matters.** Teams choosing a vector store and an ingestion design need to know whether they must isolate
writes from reads, for example by pausing queries during ingestion, using blue/green index copies, or adding locks.
Each option costs latency, freshness or infrastructure. Making that decision correctly requires a measurement of how
large the concurrency effect actually is.

**The gap.** Vector-store research measures index quality under updates. Milvus [4] describes consistency mechanisms
for dynamic data, and FreshDiskANN [5] and SPFresh [6] show that incrementally updated graphs keep high recall over
time. None of these measures retrieval *during* the write window in a live RAG pipeline, separates indexing delay
from degradation, or carries the effect through to LLM answer correctness. Streaming engines guarantee consistency
inside a micro-batch [3] but say nothing about what an external sink exposes while a batch is being committed.

**Contributions.**

1. **A complete open-source streaming RAG testbed.** Exact-revision Wikipedia capture, Kafka, a Spark Structured
   Streaming embedder with idempotent writes and per-batch commit logs, Chroma, and an Ollama answering stage. It is
   validated end-to-end: 5,000 revisions → 32,663 vectors, with checkpoint-restart and duplicate-replay checks.
2. **A measurement method that separates indexing delay from retrieval degradation.** An ABA design with fixed
   ground truth, size-matched idle baselines, visibility probes, a matched static rebuild for index-content drift,
   and tie-aware recall. The scorer is tested against synthetic cases with known answers.
3. **A decisive, bounded answer to the central question.** Concurrent writes do not degrade retrieval (≤0.07 recall
   points) or LLM answers. This holds across scale, deployment mode, query generator, HNSW implementation and the real
   pipeline. It also corrects the 5-point drop suggested by our own preliminary run.
4. **The real costs of concurrency, and the cheapest fix.** We quantify tail latency and read-uncommitted visibility
   of Spark micro-batches, and compare four write strategies. Write pacing gives ≈4.5× lower p95 latency at unchanged
   throughput.

**What is finished.** Everything above is implemented, run with three seeds per configuration, and reproducible from
one command (`run_all.sh`). The one proposal item not built is thread-level instrumentation *inside* Chroma's HNSW
code: all timing is client-side (§9).

## 2. Background and related work

### 2.1 Streaming RAG

A RAG system [1] embeds a query, retrieves the top-k most similar chunks from a vector index, and conditions an LLM
on them. In *streaming* RAG the index is a moving target: an ingestion job continuously chunks and embeds new
documents and writes them into the same index that serves queries. Two properties determine what a query can see. The
first is **acknowledgement**: when the write call returns, the writer considers the data stored. The second is
**visibility**: when a vector can actually be returned by a search.

### 2.2 HNSW

Hierarchical Navigable Small World graphs [2] organise vectors in layers of proximity graphs. A search starts at an
entry point in the top layer, greedily descends, and runs a beam search of width `ef_search` in the bottom layer. An
insert assigns the new node a random level, searches for its nearest neighbours with width `ef_construction`, links it
to up to `M` neighbours per layer, and prunes the neighbours' links. HNSW supports incremental inserts. The original
formulation does not specify what a concurrent search observes while an insert is relinking the graph. A search
could, in principle, traverse a node that is only partially linked. `ef_search` trades recall for speed and therefore
sets the baseline approximation error that any concurrency effect must be separated from.

### 2.3 Chroma

Chroma is an open-source vector database [10] widely used in RAG stacks. It runs either as an HTTP server or embedded
in the application process (`PersistentClient`), and indexes vectors with HNSW (configurable `space`, `max_neighbors`,
`ef_construction`, `ef_search` and `sync_threshold`). Our preliminary experiment (Experiment 0) assumed that Chroma
serves recent writes before they are fully indexed. Rather than rely on assumptions about its internals, we treat
Chroma as a black box and add a second implementation, `hnswlib` [11], which inserts directly into the live graph.

### 2.4 Spark Structured Streaming and external sinks

Spark Structured Streaming [7] processes a stream as a sequence of micro-batches, building on the D-Streams model
[3]. With `foreachBatch`, user code writes each micro-batch to an external system, and Spark records progress in a
checkpoint after the batch succeeds. This gives at-least-once delivery to the sink (exactly-once if the sink writes
are idempotent), but it does not make the sink's state change atomically. A batch written as several API calls
becomes visible call by call.

### 2.5 Related work and positioning

| Work | Established | What this project adds |
|---|---|---|
| Lewis et al. [1], RAG | Retrieval from an updatable non-parametric memory improves factual accuracy | Measures retrieval **and** answer accuracy while that memory is being updated |
| Malkov & Yashunin [2], HNSW | Logarithmic search; incremental inserts | Measures concurrent insert-and-search behaviour on two implementations |
| Zaharia et al. [3]; Armbrust et al. [7] | Micro-batch consistency inside the engine | Shows a Spark micro-batch becomes visible in the sink progressively, not atomically, and quantifies it |
| Wang et al. [4], Milvus | Dynamic updates with internal consistency in a distributed store | Tests the lighter embedded/server Chroma runtime common in RAG, end-to-end to answer quality |
| Singh et al. [5], FreshDiskANN; Xu et al. [6], SPFresh | Updated graphs keep recall high over time | Agrees with their recall findings and extends them to the concurrent query window, isolation costs and LLM answers |

## 3. Problem formulation and objectives

**Setting.** Let $B$ be the baseline vectors loaded before measurement. A writer adds batches $b_1, b_2, \dots$; batch
$b$ is *acknowledged* at time $t_{ack}(b)$ when its write call returns, and becomes *visible* at $t_{vis}(b)$, the
first time a search for its own vectors returns them. A query $q$ issued at time $t$ returns a result list $R(q,t)$ of
$k=10$ ids.

**Ground truth.** The acknowledged set is $A(t) = B \cup \{v \in b : t_{ack}(b) < t\}$, and the visible set is
$V(t) = B \cup \{v \in b : t_{vis}(b) \le t\}$. The exact top-k by cosine similarity $s(q,v)$ over a set $S$ is
$G_k(q,S)$, and $s_k(q,S)$ is the k-th best score.

**Tie-aware recall.** 42% of our vectors have an exact twin (Wikipedia revisions repeat paragraphs), so the "true"
top-k is often ambiguous. A returned vector counts as a hit if it belongs to $S$ and scores at least as high as the
k-th best:

$$\text{recall}(q,t;S) = \frac{1}{k}\,\big|\{r \in R(q,t) : r \in S,\ s(q,r) \ge s_k(q,S) - \epsilon\}\big|$$

**Metrics.**
- **CRD** (Concurrent Retrieval Degradation, from the proposal): $\text{CRD} = \overline{\text{recall}}_{idle} -
  \overline{\text{recall}}(q,t;A(t))$, where the idle baseline is measured on a quiescent index **of the same size**.
- **Paired degradation** (the ABA design): with a fixed query set $Q$ and writes that cannot change the true top-k,
  $D = \frac{1}{|Q|}\sum_{q\in Q}\big[\text{recall}_A(q) - \text{recall}_B(q)\big]$, phase A before writes and phase B
  during writes.
- **Visibility lag:** $L(b) = t_{vis}(b) - t_{ack}(b)$.
- **Read-uncommitted count:** $U(q,t) = |\{r \in R(q,t) : t_{ack}(\text{batch}(r)) \ge t\}|$, results from a batch not
  yet acknowledged.
- **Flicker:** a vector that was returned for its own query and later is not, with no deletes in the workload.
- **Detection limit:** the 95% upper confidence bound of $D$ pooled over runs, i.e. the largest loss the data cannot
  rule out.

**Hypothesis (from the proposal).** $H_1$: concurrent writes reduce recall ($D>0$, CRD $>0$) and answer accuracy.

**Research questions.**
- **RQ1** Do concurrent writes degrade retrieval once baseline approximation error and indexing delay are removed? How
  large an effect can we rule out?
- **RQ2** How long after acknowledgement does a write become searchable, and is anything ever lost?
- **RQ3** Which failure modes from the proposal actually occur: missed acknowledged writes, inconsistent results,
  wrong answers?
- **RQ4** What do write-locking, read-epoch snapshots and write pacing cost and buy?
- **RQ5** Does the answer hold for the real Kafka → Spark → Chroma pipeline and for LLM answer quality?

## 4. System architecture and design rationale

```
 ┌───────────────────────────── ingestion pipeline ─────────────────────────────┐
 Wikimedia SSE → wiki_producer.py → Kafka → stream_job.py (Spark foreachBatch) → Chroma
   exact revisions via API          topic    chunk → embed (MiniLM) → upsert     HNSW
   → schema-v2 JSONL (+SHA-256)              → per-batch commit log
 └───────────────────────────────────────────────────────────────────────────────┘
 ┌───────────────────────────── measurement system ─────────────────────────────┐
 frozen split → precompute (same chunker + model) → harness: writer │ queries │ probes
            → raw logs → offline scorer → sweeps + statistics → tables / figures
 answer evaluation: questions → timed retrieval → Ollama answers → accuracy
 └───────────────────────────────────────────────────────────────────────────────┘
```

The **ingestion pipeline** is the system under study. The **measurement system** drives the same index under
controlled conditions and scores it offline. Key design decisions:

| Decision | Rationale |
|---|---|
| Capture **exact revisions**, freeze the dataset with SHA-256 hashes | Every experiment sees identical bytes; results are attributable to the experimental factor, not to data drift |
| Deterministic chunk IDs `{page}-{rev}-{chunk}`, idempotent upserts | Spark retries and duplicate replays cannot create phantom vectors, so a count mismatch can only mean loss |
| **Precompute embeddings** with the pipeline's exact chunker and model | Embedding speed (~33 vectors/s on CPU) would otherwise cap the write rate; precomputing lets rate and batch size be set exactly and independently, as the mid-report required |
| **ABA with decoy writes** | Random decoy vectors stress the index exactly like real inserts but essentially never enter a real query's top-k, so ground truth stays fixed. Any difference between A and B is degradation, not new data |
| **Size-matched idle baselines** | Recall falls naturally as an index grows; comparing a growing index to a full idle index would mistake growth for degradation |
| **Probes on twin-free vectors only**, one task per batch | A probe for a vector with exact twins could be satisfied by the twin; a shared probe queue would measure its own backlog |
| **Offline scoring** from raw timestamped logs | The hot path only records; every metric can be recomputed or corrected without re-running |
| **Mitigations on the client side** | They work with an unmodified Chroma, which is how a RAG team would deploy them |
| **Two deployment modes and a second HNSW library** | Separates effects of HTTP serving, in-process execution and Chroma's specific design from HNSW itself |
| **Real-pipeline runs** in addition to controlled replay | Shows where the real system sits on the write-pressure axis and how Spark commits look from the index |

## 5. Algorithms and methods

**5.1 Concurrent harness (one run).**

```
create collection (M=16, ef_construction=100, ef_search, sync_threshold); add baseline B; wait
start query workers:  every 1/qps: pick query q (fixed set, or 50% "recent" + 50% uniform)
                      t_issue ← now; R ← query(q, k); log(q, t_issue, t_return, R)
start writer (after pre_s): for each batch b of size β at rate ρ:
                      sleep until t0 + pre_s + start(b)/ρ; [mitigation]; add(b); t_ack(b) ← now
                      submit probe(b)
probe(b):  pick ≤3 twin-free vectors of b; poll query(v, 5) until each returns itself → t_vis(b) (timeout 5 s)
after last ack + post_s: stop queries; audit: count() and self-query of every written twin-free vector
```

**5.2 Scoring.** For each logged query, the scorer reconstructs $A(t)$ and $V(t)$ from the acknowledgement and probe
logs (using the time the query *started executing*, so lock waits are not misattributed), computes exact top-k with a
dense dot product over the candidate set, and applies tie-aware recall. Each top-k member missing from $R$ is classed
as a **lag miss** (its batch not yet visible), **same-batch miss** (another vector of its batch was returned) or
**approximation miss**. The scorer also reports per-phase recall, latency and error rates, the paired A−B difference
(matching by query), visibility lag, read-uncommitted counts, throughput, and freshness (logical arrival → ack).

**5.3 Consistency tests.** *Flicker*: after a probe vector first appears, it is re-queried every 10 ms for 0.5 s; any
absence is a flicker. *Storage versus index path*: the probe polls `get()` (by id) and `query()` (by similarity) in
the same loop. Because calling one before the other biases the measured order by one round trip, the order is
alternated by batch parity. A true lead shows the same sign in both groups, pure bias opposite signs, and the
debiased lead is the mean of the two medians.

**5.4 Mitigations.**
- *Write-lock*: a writer-preferring reader/writer lock; a batch write excludes all queries.
- *Read-epoch snapshot*: every batch stamps `epoch=b`; queries filter `epoch ≤ E`, where $E$ is the last fully
  acknowledged batch, so a reader never sees a batch in progress. It is scored against its own epoch's data, with
  staleness $t - t_{ack}(E)$ reported.
- *Write pacing*: a logical batch of β vectors that arrives at once is split into sub-batches of size p, spread evenly
  over the batch's arrival interval β/ρ, so the index never absorbs one large burst.

**5.5 Matched static rebuild (contrast).** For the `hnswlib` runs, recall drifted down as decoys accumulated and
stayed down after writes stopped, which is a content effect, not a concurrency effect. We rebuild each run's index
with no concurrent queries (same parameters, seed, batch order and insert threads), pause at 9 checkpoints, run the
same fixed queries, and compare each concurrent query with the static index interpolated at its acknowledged write
count.

**5.6 Answer-level evaluation.** 250 questions are generated by an LLM from chunks of the incremental split, each
with a known gold chunk. During a run, each question is asked immediately after its gold chunk is acknowledged. The
top-5 chunks are given to the answering LLM (temperature 0), and an answer is correct if it contains the
normalised gold answer. Answers are cached by (question, retrieved ids), so an unchanged context yields an identical
answer and differences between conditions come only from retrieval.

**5.7 Statistics.** Three seeds per configuration; 95% Student-t intervals across seeds; queries paired by source
across phases; pooled detection limits use a t-interval over runs; answer accuracy differences use a paired
bootstrap over questions (5,000 resamples).

## 6. Implementation and GitHub source-code walkthrough

The repository (https://github.com/imdevshah/ragtear/tree/testbranch) has two layers. The root holds the ingestion pipeline. `crd/`
holds the measurement system. `results/` holds every table, figure and per-run score used in this report.

```
ragtear/
├── wiki_producer.py   prepare_dataset.py   stream_job.py   sink.py   verify.py   common.py   make_questions.py
├── Dockerfile   docker-compose.yml   requirements.txt          # pipeline container (Python 3.11, Java 17, Spark 3.5.1)
├── data/wiki-5000.jsonl   data/task1-5000-split/              # frozen dataset + manifest of hashes
├── runs/task1-5000/   runs/workflow-task1-5000/               # dataset validation evidence
├── crd/                                                       # measurement system (18 modules)
├── tests/test_pipeline.py  tests/test_dataset.py  tests/test_crd.py
├── run_all.sh   requirements-crd.txt                          # one-command reproduction
└── results/  (CSV tables, figures/, run_scores/, answer_cache.json, environment.json)
```

**6.1 Ingestion pipeline.**
- **`wiki_producer.py`.** `live` subscribes to the Wikimedia SSE stream and keeps human, non-minor, main-namespace
  English edits. For each, it fetches *that exact revision* through the MediaWiki API (`revids=`), strips wikitext with
  `mwparserfromhell`, and writes a schema-v2 record (`page_id`, `rev_id`, `edit_ts`, `text`, `text_sha256`, …).
  `replay` publishes a file to Kafka at a target rate with `acks=all`, waiting on delivery futures so throughput
  reflects acknowledged sends.
- **`prepare_dataset.py`.** Validates every record, splits 2,000/3,000 in capture order, and writes a manifest with
  hashes and expected vector counts.
- **`stream_job.py`.** `prepare_run` pins the run configuration in a manifest and refuses changed settings under the
  same run ID. `build_payload` chunks each record (`common.chunk_text`: 200-token windows, 40-token overlap, using
  tokenizer offsets so the original text is preserved), builds IDs and metadata, and rejects conflicting content for
  an ID. `process_batch` embeds with normalised MiniLM, **refuses any chunk over the model's token limit** instead of
  truncating it silently, calls the sink, and atomically writes one JSON record per batch with Kafka offsets, vector
  IDs, content hashes and wall/monotonic timestamps.
- **`sink.py`.** Connects to the Chroma server, checks database readiness rather than just the heartbeat, creates the
  collection with fixed HNSW settings, and refuses a collection whose settings or model pin differ.
  `ChromaSink.upsert` writes in chunks of up to 500.
- **`verify.py`.** Checks a stopped run against its batch logs and the dataset: exact ID set, content hashes,
  metadata, ownership by the latest batch, timestamp order, and an optional self-retrieval test.

**6.2 Measurement system (`crd/`).**
- **`precompute.py`, `qvecs.py`, `twins.py`.** Embed both splits once with the pipeline's chunker and model (the
  results match the 32,663 vectors produced by Spark), build one query vector per chunk from a 25-word span, and
  mark exact twins.
- **`data.py`.** Loads the precomputed world and deterministically generates decoys and synthetic scale-up vectors.
- **`harness.py`.** The algorithm of §5.1. The writer, query workers, per-batch probe pool, flicker-watch pool and
  timed QA dispatcher run as threads. Server or embedded mode is chosen with `--embedded`, and mitigations with
  `--mitigation`.
- **`score.py`.** The `Truth` class computes exact top-k and tie-aware hits. `score_run` produces `score.json`
  (summary) and `per_query.csv`.
- **`suite.py`.** Declares every sweep as data, builds run names from parameters, skips finished runs, and restarts
  Chroma when its memory passes 4 GiB (deleted collections otherwise accumulate).
- **`analyze.py`, `plots.py`.** Group runs by configuration, attach size-matched idle baselines, compute intervals,
  and draw figures.
- **`contrast.py`, `contrast_static.py`.** The `hnswlib` harness and its matched static control.
- **`answer_eval.py`, `make_questions.py`.** Question generation, timed retrieval under six conditions, and cached
  answering.
- **`e2e.py`, `e2e_report.py`.** Run the real pipeline in Docker with concurrent host-side queries. They convert
  Spark's batch records into acknowledgement times, and analyse write bursts and read-uncommitted visibility.
- **`locustfile.py`, `locust_run.py`.** Drive the same workload with Locust and convert its log into the scorer's
  schema.

**6.3 Raw data format.** Each run directory holds `config.json` (all parameters, plus the audit),
`acks.jsonl` (batch, vector range, issue/lock/ack times), `queries.jsonl` (query source, phase timestamps,
returned ids, error), `probes.jsonl` (ack and visible times, flicker counts) and, for QA runs, `qa.jsonl`. All
times share one monotonic clock per run.

**6.4 Engineering problems solved along the way.** The pipeline image hard-coded an x86 Java path; it now resolves
Java for any architecture. A shared probe queue inflated lag to seconds; probes now run one task per batch. A
`get`/`query` comparison was biased by call order; it is now alternated and debiased. Chroma's memory grew across
hundreds of collections; the runners restart it automatically. Every fix was confirmed by re-running the affected
measurement.

## 7. Experimental setup

**Hardware.** One Apple M5 laptop (10 cores, 16 GB RAM, arm64). Docker Desktop with 10 CPUs and 7.7 GiB of memory,
running the Chroma server (and Kafka and Spark for the real-pipeline runs). Clients run on the host.

**Software.** Chroma 1.5.9 (server image and Python client); `hnswlib` 0.8.0; Kafka 3.8.0; pipeline container with
Python 3.11, Java 17, Spark 3.5.1 and PyTorch 2.6.0 (CPU); experiment environment with Python 3.13.7,
sentence-transformers 6.3.0, transformers 5.22.2, PyTorch 2.15.0 and Locust 2.47.0; Ollama 0.40.16 with `qwen3:8b`.
The exact versions are recorded in `results/environment.json` and pinned in `requirements*.txt`.

**Dataset.** 5,000 English-Wikipedia revisions (3,275 articles) captured live on 2026-11-13 and frozen by SHA-256.
Baseline split: 2,000 records → 12,866 vectors. Incremental split: 3,000 records → 19,797 vectors. Embeddings come
from `all-MiniLM-L6-v2` [8, 9] (384 dimensions, normalised, cosine), with 200-token chunks and 40-token overlap.

**Index parameters.** M=16, ef_construction=100, ef_search=50 (10 in the weak-search ablation), sync_threshold=1,000
(100 and 10,000 in the ablation), k=10 (k=5 for answer generation).

**Workloads (248 runs; 3 seeds each, seeds 0–2).**

| Suite | Runs | Writes | Queries | Varied |
|---|---|---|---|---|
| ABA (pure degradation) | 54 | 12,000 decoys | 60/s, 200 fixed baseline queries; 8 s before / 8 s after | rate 500–5,000/s × batch 32/128/512; `ef_search` 10; `sync_threshold` 100/10,000 |
| Visibility | 54 | 4,000 real | 0 or 60/s | rate × batch × query load |
| Natural workload + idle baselines | 12 + 30 | 8,000 real | 50/s, 50% recent / 50% uniform | rate 500/2,000 × batch 32/512; idle at 5 index sizes |
| Mitigations, pacing | 21 | 8,000 real | 50/s | write-lock, read-epoch, paced (32, 64) |
| Consistency | 12 | 4,000 real | 60/s | rate × batch |
| Scale, embedded | 24 | 12,000 decoys | 60/s | +87k / +187k synthetic vectors; in-process Chroma |
| `hnswlib` contrast | 18 | 30,000 decoys | 120/s | rate × batch; ±write-lock |
| Locust cross-check | 3 | 12,000 decoys | Locust, 4 users × 15/s | query generator |
| Answer evaluation | 18 | 19,797 real | 250 timed questions | idle, writes, `ef_search` 10, write-lock, read-epoch |
| Real pipeline | 2 | 600 / 2,000 records via Kafka → Spark | 30–40/s | none (system as deployed) |

**Baselines.** Phase A of the same run (ABA); an idle index of matched size (natural workload); a static rebuild at
matched content (`hnswlib`); idle retrieval with the same questions (answers).

**Measurement procedure.** Fresh collection per run; baseline loaded and allowed to settle; all events stamped with
one monotonic clock; offline scoring from raw logs; write audit at the end of each run.

**Reproducing each result.** `./run_all.sh --with-e2e` reruns everything (resumable). Individual results:

| Result | Command | Output |
|---|---|---|
| Table 1 (detection limit), Fig. 1 | suites `aba`, `scale`, `embedded`, `contrast`; `python -m crd.contrast_static`; `crd.locust_run` | `results/aba.csv`, `results/contrast_per_run.csv`, `results/run_scores/` |
| Visibility (§8.2) | `python -m crd.suite vis` | `results/vis.csv` |
| Failure modes (§8.3) | `python -m crd.suite consist`; suite `natural` | `results/consistency.csv`, `results/natural.csv` |
| Table 2 (ablations) | suites `aba`, `scale`, `embedded`, `contrast`; `crd.locust_run` | `results/aba.csv`, `results/contrast_per_run.csv` |
| Fig. 2 (`hnswlib` contrast) | `python -m crd.suite contrast` then `python -m crd.contrast_static` | `results/contrast_per_run.csv` |
| Table 3, Fig. 3 (mitigations) | suites `natural`, `mitig`, `paced` | `results/natural.csv` |
| Table 4 (real pipeline) | `python -m crd.e2e`, `python -m crd.e2e_report` | `results/e2e_report.csv` |
| Table 5 (answers) | `python -m crd.answer_eval prep / retrieve / answer` | `results/answer_summary.csv` |

## 8. Results, ablation and implications

### 8.1 RQ1: concurrent writes do not degrade retrieval

With ground truth held fixed, recall during writes equals recall before writes. Per configuration, the paired loss
ranges from −0.0010 to +0.0021 across all 12 rate × batch cells, and no interval excludes zero (Fig. 1, left).
Pooling runs gives a tight bound on how large an effect could have gone unnoticed:

**Table 1. Detection limit (paired recall@10 loss during writes; positive = worse).**

| Scope | Runs | Mean loss | 95% CI | Rules out losses above |
|---|---|---|---|---|
| Chroma server, 13k vectors | 42 | +0.0007 | ±0.0004 | 0.11 points |
| Chroma server, 100k–200k vectors | 12 | −0.0001 | ±0.0009 | 0.08 points |
| Chroma embedded | 12 | −0.0001 | ±0.0011 | 0.10 points |
| **All Chroma runs, normal search** | **69** | **+0.0004** | **±0.0004** | **0.07 points** |
| `hnswlib`, vs matched static index | 12 | +0.0004 | ±0.0015 | 0.19 points |

The small positive pooled value at 13k vectors matches index-content drift we measured directly: recall after all
decoys are written (phase C) is 0.0013 below phase A, and phase B sits part-way. Its upper bound is about 50× smaller than the
5.4-point loss our preliminary run suggested. **The hypothesis $H_1$ is not supported.** The mid-report's preliminary run
(94.6% recall at 1,000 writes/s) does not reproduce once rate and batch size are varied independently, ties are
handled, and the baseline is matched. Recall stays at 98–99%.

![Fig. 1](results/figures/fig1_degradation_vs_latency.png)
*Fig. 1. Left: recall loss during writes (points, 95% CI) is indistinguishable from zero at every write rate and
batch size. Right: query p95 latency during writes grows with batch size, from 5.8 ms idle to 10–78 ms.*

### 8.2 RQ2: writes become searchable almost immediately and are never lost

Across 54 visibility runs, a write is searchable a median of 7–46 ms after acknowledgement (p95 9–161 ms, maximum
215 ms). Lag grows with write pressure and batch size, not with query load. No batch was ever left invisible.
Across 210 audited concurrent runs (2.28 million vectors written), the stored count always equalled the expected
count.

### 8.3 RQ3: which failure modes occur

| Proposed failure mode | Observed |
|---|---|
| Acknowledged write missing from retrieval | **No.** Lag of tens of ms; zero lost writes. |
| Inconsistent results while the index updates | **Flicker: no** (0 in 35,384 checks). **Storage vs index path: consistent** (debiased lead 0.0–3.3 ms). **Read-uncommitted: yes.** Queries return vectors from a batch still being written: 0.001–0.056 per query in the controlled workload, growing with batch size. |
| Wrong answers from missing documents | **No** at normal search settings (§8.6). |

### 8.4 Ablations

**Table 2. What changes the result, and what does not.**

| Factor varied | Effect on recall during writes | Effect on latency during writes |
|---|---|---|
| Write rate 500 → 5,000/s (to the throughput ceiling, ~1,100–2,400/s) | none | rises, then plateaus at saturation |
| Batch size 32 → 512 | none | p95 10 → 78 ms |
| `sync_threshold` 100 / 1,000 / 10,000 | none (−0.0000 ± 0.0034; +0.0014 ± 0.0014) | — |
| Index size 13k → 100k → 200k | none (loss ≤ 0.0012, CIs include 0) | p95 30 → 68 → 105 ms |
| Embedded instead of server | none | p95 up to 160–294 ms (from 2–3 ms idle) |
| Query generator: Locust instead of our harness | none (−0.0006 ± 0.0068) | same direction; magnitude depends on client |
| HNSW implementation: `hnswlib` | none vs matched static (+0.0004 ± 0.0015) | **none** (p95 ≈ 0.5 ms) |
| **Weak search (`ef_search` 10)** | **small loss: +0.0065 ± 0.0034** (0.3–1.0 points, all 4 cells positive) | — |

Two implications follow. First, the only lever that turns concurrency into a recall loss is a deliberately weak
search setting, and even then it costs under one point. Second, because raw HNSW shows no latency cost under writes
while Chroma does, Chroma's latency tails most likely come from its write path rather than from graph traversal. We
did not instrument Chroma's internals, so this is a hypothesis.

![Fig. 2](results/figures/fig7_hnswlib_contrast.png)
*Fig. 2. `hnswlib` contrast. Left: recall drifts as 30,000 decoys accumulate, identically with and without concurrent
queries. Middle: the concurrency effect against the matched static index is zero. Right: write-locking raises p95
latency from 0.5 ms to 68–888 ms. Raw HNSW also showed the one partial-graph failure in the study: 1 search in 20,043
during writes returned fewer than k results; Chroma returned 0 errors.*

### 8.5 RQ4: mitigations buy isolation and latency, not accuracy

**Table 3. Write strategies at 2,000 writes/s, logical batches of 512 (natural workload).**

| Strategy | p95 latency | Write throughput | Freshness (arrival → ack) | Half-committed reads / query | Recall |
|---|---|---|---|---|---|
| None | 57 ms | 1,987/s | 207 ms | 0.056 | 0.979 |
| **Paced, sub-batch 64** | **12.8 ms** | **2,001/s** | **146 ms** | 0.019 | 0.986 |
| Paced, sub-batch 32 | 11.6 ms | 1,586/s | 665 ms | 0.004 | 0.982 |
| Write-lock | 195 ms | 2,018/s | 198 ms | **0** | 0.977 |
| Read-epoch snapshot | 265 ms | 1,088/s | 2.1 s | **0** | 0.989 (own epoch; staleness 0.6 s) |

Recall differences are within noise, as RQ1 predicts. **Write pacing is the clear winner on cost.** It gives 4.5×
lower tail latency and full throughput, and also had lower freshness delay than unpaced writes (146 vs 207 ms), consistent with large bursts no longer queuing. Strict
isolation from half-committed batches requires write-locking or epoch filtering, at 3.4× and 4.6× the latency here
(up to 11× and 19× at batch 32). Our read-epoch is a client-side metadata filter; a server-side snapshot could be
cheaper. On `hnswlib`, locking at the heaviest load starved queries: 105 were served during writes against 1,482
without the lock.

![Fig. 3](results/figures/fig3_mitigations.png)
*Fig. 3. Mitigations at 2,000 writes/s: recall is unchanged; latency and throughput separate the strategies.*

### 8.6 RQ5: the real pipeline and LLM answers

**Table 4. Real Kafka → Spark → Chroma pipeline (2 runs, 179 queries overlapping a Spark write burst).**

| Measure | Result |
|---|---|
| Pipeline write rate | ~33 vectors/s overall, bounded by CPU embedding, not by the index |
| Shape of writes reaching Chroma | bursts of 0.6–0.8 s at ~1,100–1,200 vectors/s; ~2.5% of the time |
| Recall of in-burst queries that saw no uncommitted vector | 0.995, identical to queries outside bursts |
| In-burst queries that saw vectors of the micro-batch still being committed | 11–19% |
| Query p95 latency: in a burst / outside | 285–349 ms / 3.2 ms (median 4–9 ms / 2.7 ms) |

The real pipeline sits far below the stress grid because embedding, not the index, is the bottleneck. Its writes
reach the index in short bursts. The one visible artefact is that a Spark micro-batch, written as several 500-vector
calls and checkpointed only at the end, becomes visible progressively. This is exactly the sink-state gap that
micro-batch consistency [3, 7] does not cover.

**Table 5. LLM answer accuracy (250 questions × 3 seeds per condition; paired bootstrap 95% CI).**

| Condition | Accuracy | Change |
|---|---|---|
| Idle | 0.677 | |
| Concurrent writes, 2,000/s | 0.683 | +0.005 [−0.025, +0.035] vs idle |
| + write-lock / + read-epoch | 0.685 / 0.685 | +0.003 vs unprotected |
| Weak search, idle | 0.555 | −0.123 [−0.159, −0.091] vs idle |
| Weak search + concurrent writes | 0.541 | −0.013 [−0.047, +0.021] vs weak search idle |

Answer quality follows retrieval quality: writes leave it unchanged, while the search setting moves it by 12 points.

### 8.7 Implications

| Concern | Evidence | Recommendation |
|---|---|---|
| Fresh documents missing | Searchable within tens of ms; none lost | No special handling needed |
| Recall falling during ingest | ≤0.07 points at normal search | Keep `ef_search` at a normal value; do not pause queries |
| Latency spikes during ingest | p95 grows with batch size, index size, embedded mode | **Pace writes in small sub-batches** |
| Queries seeing part of a micro-batch | 11–19% of in-burst queries on the real pipeline | Lock or epoch-filter only if the application needs batch atomicity |

## 9. Limitations and threats to validity

- **Internal validity.** All timing is client-side. Visibility is resolved to the probe's polling interval
  (~milliseconds), and Spark acknowledgement is per micro-batch, not per vector. Decoy writes hold ground truth
  fixed but slightly change graph navigability; we measured that drift and it biases results *towards* finding
  degradation, so our bounds are conservative.
- **Construct validity.** Recall@10 is tie-aware because of duplicate chunks. Answer correctness uses one LLM and a
  substring match against generated gold answers; about 22% of questions fail in every condition (a property of the
  retriever, held constant across conditions).
- **External validity.** One machine. Chroma 1.5.9 and `hnswlib` 0.8.0. Insert-only workloads (no updates or
  deletes). Indexes above 13k vectors are partly synthetic. Two real-pipeline runs, one capturing 5 of its 10 batches.
  Chroma write rates above ~2,400/s were not reachable on this hardware.
- **Statistical.** Three seeds per cell. With 26 ABA cells, about one chance exceedance at 95% is expected (we observe
  two: one in the weak-search group, one borderline in the `sync_threshold` sweep). The pooled bounds in Table 1 do
  not depend on any single cell.

## 10. Conclusion and future work

We set out to measure how concurrent index writes affect retrieval and answers in a streaming RAG system, and we
delivered a complete answer. With a testbed that runs from live Wikipedia capture to LLM answers, and a measurement
method that separates indexing delay from degradation, we showed that concurrent writes cost at most 0.07 recall
points across scale, deployment mode, query generator, HNSW implementation and the real Spark pipeline, and do not
change answer accuracy. Freshly written documents are searchable within tens of milliseconds and are never lost. The
costs that do exist are tail latency and progressive visibility of Spark micro-batches, and write pacing removes most
of the latency cost for free. For practitioners, the conclusion is to keep serving queries during ingestion, pace the
writes, and reserve locking for applications that need batch atomicity.

**Future work.** (1) Instrument Chroma's write path to confirm where its latency tails originate. (2) Extend the
workload to updates and deletes, where stale or resurrected vectors are possible. (3) Run real (non-synthetic) indexes
of millions of vectors on server hardware, including distributed stores such as Milvus [4]. (4) Implement server-side
atomic batch visibility and compare it with client-side locking and epochs. (5) Use GPU embedding so the real
pipeline reaches the write rates of the stress grid.

## 11. Key references

[1] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS, 2020.
[2] Y. A. Malkov and D. A. Yashunin, "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical
Navigable Small World Graphs," IEEE TPAMI, vol. 42, no. 4, 2018.
[3] M. Zaharia, T. Das, H. Li, T. Hunter, S. Shenker, and I. Stoica, "Discretized Streams: Fault-Tolerant Streaming
Computation at Scale," SOSP, 2013.
[4] J. Wang et al., "Milvus: A Purpose-Built Vector Data Management System," SIGMOD, 2021.
[5] A. Singh, S. J. Subramanya, R. Krishnaswamy, and H. V. Simhadri, "FreshDiskANN: A Fast and Accurate Graph-Based ANN
Index for Streaming Similarity Search," arXiv:2105.09613, 2021.
[6] Y. Xu et al., "SPFresh: Incremental In-Place Update for Billion-Scale Vector Search," SOSP, 2023.
[7] M. Armbrust et al., "Structured Streaming: A Declarative API for Real-Time Applications in Apache Spark," SIGMOD, 2018.
[8] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," EMNLP-IJCNLP, 2019.
[9] W. Wang et al., "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained
Transformers," NeurIPS, 2020.
[10] Chroma, open-source vector database, v1.5.9. https://github.com/chroma-core/chroma
[11] hnswlib, header-only HNSW library, v0.8.0. https://github.com/nmslib/hnswlib
[12] Locust, load-testing framework. https://locust.io · Ollama, local LLM runtime. https://ollama.com
