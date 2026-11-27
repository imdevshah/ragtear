"""Concurrent write/query experiment against a Chroma HTTP server.

Timeline of a concurrent run (t0 = run start, one monotonic clock):
    [0, pre_s)            phase A: queries only (control, index quiesced)
    [pre_s, last ack]     phase B: writer active, queries concurrent
    (last ack+settle, ..] phase C: writes stopped, index settling (control)
A write is *acknowledged* when collection.add() returns (t_ack).

Controls
  --writes decoy --targets baseline : ABA design, fixed ground truth -> pure degradation
  --writes real  --targets mixed    : natural workload (recent + uniform queries)
  --qps 0                           : visibility-only experiment (probes, no query load)
Mitigations (client-side, server unmodified): none | write_lock | read_epoch
"""
import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chromadb
import httpx

from crd.data import load_world
from crd.rwlock import RWLock


def connect(host, port):
    c = chromadb.HttpClient(host=host, port=port)
    c._server._session.timeout = httpx.Timeout(120, connect=10)
    return c


def add_chunked(col, ids, vecs, epochs, chunk=500):
    for i in range(0, len(ids), chunk):
        col.add(ids=ids[i:i + chunk], embeddings=vecs[i:i + chunk].tolist(),
                metadatas=[{"epoch": e} for e in epochs[i:i + chunk]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["concurrent", "idle"], default="concurrent")
    ap.add_argument("--mitigation", choices=["none", "write_lock", "read_epoch", "paced"], default="none")
    ap.add_argument("--writes", choices=["real", "decoy"], default="real")
    ap.add_argument("--targets", choices=["mixed", "baseline"], default="mixed")
    ap.add_argument("--rate", type=float, default=100, help="target vectors/s written")
    ap.add_argument("--batch", type=int, default=32, help="vectors per add() call")
    ap.add_argument("--n-write", type=int, default=6000)
    ap.add_argument("--qps", type=float, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--p-recent", type=float, default=0.5)
    ap.add_argument("--p-pair", type=float, default=0.1)
    ap.add_argument("--n-fixed", type=int, default=200, help="fixed query set size for --targets baseline")
    ap.add_argument("--pre-s", type=float, default=0.0)
    ap.add_argument("--post-s", type=float, default=3.0)
    ap.add_argument("--idle-seconds", type=float, default=10.0)
    ap.add_argument("--probe-workers", type=int, default=8)
    ap.add_argument("--ready-file", default=None, help="write wall-clock t0 here once the timeline starts (Locust driver)")
    ap.add_argument("--scale-n", type=int, default=0,
                    help="extra SYNTHETIC baseline vectors (perturbed real ones) for the scale extension")
    ap.add_argument("--embedded", action="store_true",
                    help="run Chroma in-process (PersistentClient shared by all threads) instead of the HTTP server")
    ap.add_argument("--pace-size", type=int, default=32, help="paced mitigation: sub-batch size")
    ap.add_argument("--consistency", action="store_true",
                    help="also time get()-visibility and watch for flicker (found then not found)")
    ap.add_argument("--qa", default=None, help="artifacts/qa_set.json: timed question queries (answer-level eval)")
    ap.add_argument("--qa-delay-ms", type=float, default=0.0, help="ask each question this long after its gold chunk is acked")
    ap.add_argument("--qa-k", type=int, default=5)
    ap.add_argument("--ef-search", type=int, default=50)
    ap.add_argument("--sync-threshold", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--out", default="runs_crd")
    args = ap.parse_args()

    W = load_world(args.n_write, args.writes, args.scale_n)
    nb, nb_real, n_write = W["nb"], W["nb_real"], W["n_write"]
    assert not args.scale_n or args.targets == "baseline", "scale runs use fixed baseline queries"
    w_ids, w_vecs, q_all = W["w_ids"], W["w_vecs"], W["q"]
    logical = [(s, min(s + args.batch, n_write)) for s in range(0, n_write, args.batch)]
    batches, sched = [], []  # batches: (idx, s, e); sched[idx] = (arrival offset s, due offset s)
    for ls, le in logical:
        arrival = ls / args.rate
        if args.mitigation == "paced":
            span = (le - ls) / args.rate  # spread sub-batches over the logical batch's arrival interval
            subs = list(range(ls, le, args.pace_size))
            for j, ss in enumerate(subs):
                batches.append((len(batches), ss, min(ss + args.pace_size, le)))
                sched.append((arrival, arrival + j * span / len(subs)))
        else:
            batches.append((len(batches), ls, le))
            sched.append((arrival, arrival))
    w_epoch = [0] * n_write
    for b, s, e in batches:
        for j in range(s, e):
            w_epoch[j] = b + 1

    import numpy as np
    twin = np.load("artifacts/twin_count.npy")
    # indices (within the written stream) whose vector has no exact twin anywhere: unambiguous probe targets
    unique_w = [j for j in range(n_write)
                if args.writes == "decoy" or twin[nb + j] == 0] if args.mode == "concurrent" else []
    unique_set = set(unique_w)

    import shutil
    import tempfile
    emb_dir = tempfile.mkdtemp(prefix="crd_embedded_") if args.embedded else None
    shared = chromadb.PersistentClient(path=emb_dir) if args.embedded else None

    def make_client():
        return shared if args.embedded else connect(args.host, args.port)
    client = make_client()
    cname = f"crd_{args.name}"
    try:
        client.delete_collection(cname)
    except Exception:
        pass
    col = client.create_collection(
        cname, embedding_function=None,
        configuration={"hnsw": {"space": "cosine", "max_neighbors": 16, "ef_construction": 100,
                                "ef_search": args.ef_search, "sync_threshold": args.sync_threshold}})
    add_chunked(col, W["b_ids"], W["b_vecs"], [0] * nb)
    if args.mode == "idle":
        add_chunked(col, w_ids, w_vecs, w_epoch)
    time.sleep(3 + args.scale_n / 15000)  # let background compaction of the preload settle

    rwlock = RWLock()
    state = {"n_acked": 0, "epoch": 0, "stop": False}
    state_lock, log_lock = threading.Lock(), threading.Lock()
    acks, queries, probes = [], [], []
    fixed = random.Random(f"fixed-{args.seed}").sample(range(nb_real), min(args.n_fixed, nb_real))
    counter = {"n": 0}
    t0 = time.perf_counter()
    t0_wall = time.time()
    if args.ready_file:
        Path(args.ready_file).write_text(str(t0_wall))

    # ---- writer -------------------------------------------------------------------
    def writer():
        for b, s, e in batches:
            arrival = t0 + args.pre_s + sched[b][0]
            due = t0 + args.pre_s + sched[b][1]
            time.sleep(max(0, due - time.perf_counter()))
            ids, vecs = w_ids[s:e], w_vecs[s:e].tolist()
            metas = [{"epoch": b + 1}] * (e - s)
            t_issue = time.perf_counter()
            if args.mitigation == "write_lock":
                with rwlock.write():
                    t_in = time.perf_counter()
                    col.add(ids=ids, embeddings=vecs, metadatas=metas)
            else:
                t_in = t_issue
                col.add(ids=ids, embeddings=vecs, metadatas=metas)
            t_ack = time.perf_counter()
            with state_lock:
                state["n_acked"], state["epoch"] = e, b + 1
            with log_lock:
                acks.append({"batch": b, "i0": s, "i1": e, "epoch": b + 1, "t_due": due - t0,
                             "t_arrival": arrival - t0,
                             "t_issue": t_issue - t0, "t_lock_acquired": t_in - t0, "t_ack": t_ack - t0})
            probe_pool.submit(probe_batch, b, s, e, t_ack)
        state["writer_done"] = time.perf_counter()

    # ---- visibility probes: one task per batch, each with its own client ----------
    tl = threading.local()

    def probe_col():
        if not hasattr(tl, "col"):
            tl.col = make_client().get_collection(cname, embedding_function=None)
        return tl.col

    def probe_batch(b, s, e, t_ack):
        c = probe_col()
        cand = [j for j in range(s, e) if j in unique_set]
        samples = sorted({cand[0], cand[len(cand) // 2], cand[-1]}) if cand else []
        if not samples:  # every vector in this batch has an exact twin: visibility not measurable
            with log_lock:
                probes.append({"batch": b, "t_ack": t_ack - t0, "polls": 0, "t_visible": None,
                               "unprobeable": True})
            return
        first, g_first, polls = {}, {}, 0
        # poll the index path (query) and, in consistency mode, the storage path (get) together,
        # so the two first-seen times are directly comparable
        while time.perf_counter() - t_ack < 5 and (len(first) < len(samples) or
                                                   (args.consistency and len(g_first) < len(samples))):
            for j in samples:
                def poll_query():
                    if j not in first:
                        r = c.query(query_embeddings=[w_vecs[j].tolist()], n_results=5, include=[])
                        if w_ids[j] in r["ids"][0]:
                            first[j] = time.perf_counter()

                def poll_get():
                    if args.consistency and j not in g_first and c.get(ids=[w_ids[j]], include=[])["ids"]:
                        g_first[j] = time.perf_counter()
                # alternate which path is polled first (by batch parity) to cancel call-order bias
                for fn in ((poll_query, poll_get) if b % 2 == 0 else (poll_get, poll_query)):
                    fn()
            polls += 1
        t_vis = max(first.values()) if len(first) == len(samples) else None
        extra = {}
        if args.consistency:
            t_get = max(g_first.values()) if len(g_first) == len(samples) else None
            extra = {"t_get_visible": None if t_get is None else t_get - t0, "query_polled_first": b % 2 == 0}
            if t_vis is not None:
                watch_pool.submit(watch_batch, b, samples)
        with log_lock:
            probes.append({"batch": b, "t_ack": t_ack - t0, "polls": polls,
                           "t_visible": None if t_vis is None else t_vis - t0, **extra})

    watch_res = {}

    def watch_batch(b, samples):
        """Flicker: once a vector is searchable it must stay searchable (the experiment never deletes)."""
        c = probe_col()
        flick = watch = 0
        end = time.perf_counter() + 0.5
        while time.perf_counter() < end:
            for j in samples:
                r = c.query(query_embeddings=[w_vecs[j].tolist()], n_results=5, include=[])
                watch += 1
                flick += w_ids[j] not in r["ids"][0]
            time.sleep(0.01)
        with log_lock:
            watch_res[b] = {"flickers": flick, "watch_polls": watch}

    probe_pool = ThreadPoolExecutor(max_workers=args.probe_workers)
    watch_pool = ThreadPoolExecutor(max_workers=16)

    # ---- query workers ------------------------------------------------------------
    def query_worker(wid):
        rng = random.Random(f"{args.seed}-{wid}")
        interval = args.workers / args.qps
        nxt = t0 + wid * interval / args.workers
        qn = 0
        while not state["stop"]:
            time.sleep(max(0, nxt - time.perf_counter()))
            nxt += interval
            if state["stop"]:
                break
            if args.mode == "concurrent":
                with state_lock:
                    n_ack, epoch = state["n_acked"], state["epoch"]
            else:
                n_ack, epoch = n_write, (batches[-1][0] + 1 if batches else 0)
            if args.targets == "baseline":
                with state_lock:
                    idx = counter["n"]
                    counter["n"] += 1
                src, kind = fixed[idx % len(fixed)], "fixed"
            elif n_ack and rng.random() < args.p_recent:
                if args.mode == "concurrent":
                    window = max(args.batch, int(args.rate * 2))
                    src = nb + max(0, n_ack - 1 - rng.randrange(min(window, n_ack)))
                else:
                    src = nb + rng.randrange(n_ack)
                kind = "recent"
            else:
                src, kind = rng.randrange(nb + n_ack), "uniform"
            q = q_all[src].tolist()
            for rep in range(2 if rng.random() < args.p_pair else 1):
                where = {"epoch": {"$lte": epoch}} if args.mitigation == "read_epoch" else None
                t_issue = time.perf_counter()
                try:
                    if args.mitigation == "write_lock":
                        with rwlock.read():
                            t_in = time.perf_counter()
                            res = col.query(query_embeddings=[q], n_results=args.k, include=[])
                    else:
                        t_in = t_issue
                        res = col.query(query_embeddings=[q], n_results=args.k, where=where, include=[])
                    ids, err = res["ids"][0], None
                except Exception as exc:  # record, never hide
                    ids, err = [], repr(exc)[:200]
                t_ret = time.perf_counter()
                with log_lock:
                    queries.append({"qid": f"{wid}-{qn}", "rep": rep, "src": src, "kind": kind,
                                    "t_issue": t_issue - t0, "t_start": t_in - t0, "t_return": t_ret - t0,
                                    "latency_ms": (t_ret - t_issue) * 1000, "epoch": epoch,
                                    "ids": ids, "error": err})
            qn += 1

    # ---- timed question queries (answer-level evaluation) -------------------------
    qa_items = json.loads(Path(args.qa).read_text()) if args.qa else []
    qa_items = [it for it in qa_items if it["gold_idx"] < n_write]
    qa_log = []
    qa_pool = ThreadPoolExecutor(max_workers=4)

    def ask_qa(item, delay_s):
        time.sleep(delay_s)
        epoch = state["epoch"] if args.mode == "concurrent" else (batches[-1][0] + 1 if batches else 0)
        where = {"epoch": {"$lte": epoch}} if args.mitigation == "read_epoch" else None
        t_issue = time.perf_counter()
        try:
            if args.mitigation == "write_lock":
                with rwlock.read():
                    res = col.query(query_embeddings=[item["qvec"]], n_results=args.qa_k, include=[])
            else:
                res = col.query(query_embeddings=[item["qvec"]], n_results=args.qa_k, where=where, include=[])
            ids, err = res["ids"][0], None
        except Exception as exc:
            ids, err = [], repr(exc)[:200]
        with log_lock:
            qa_log.append({"qid": item["qid"], "gold_chunk_id": item["gold_chunk_id"], "gold_idx": item["gold_idx"],
                           "t_issue": t_issue - t0, "latency_ms": (time.perf_counter() - t_issue) * 1000,
                           "ids": ids, "error": err})

    def qa_dispatcher():
        pending = sorted(qa_items, key=lambda it: it["gold_idx"])
        while pending and not state["stop"]:
            n = state["n_acked"]
            while pending and pending[0]["gold_idx"] < n:
                qa_pool.submit(ask_qa, pending.pop(0), args.qa_delay_ms / 1000)
            time.sleep(0.002)

    threads = []
    if args.qa and args.mode == "concurrent":
        threads.append(threading.Thread(target=qa_dispatcher, daemon=True))
    elif args.qa:  # idle control: every gold chunk is already committed; ask all questions
        for it in qa_items:
            qa_pool.submit(ask_qa, it, 0.0)
    if args.qps > 0:
        threads += [threading.Thread(target=query_worker, args=(w,), daemon=True) for w in range(args.workers)]
    if args.mode == "concurrent":
        threads.append(threading.Thread(target=writer, daemon=True))
    for t in threads:
        t.start()
    if args.mode == "concurrent":
        while "writer_done" not in state:
            time.sleep(0.05)
        time.sleep(args.post_s)
    else:
        time.sleep(args.idle_seconds)
    state["stop"] = True
    for t in threads:
        t.join(timeout=15)
    probe_pool.shutdown(wait=True)
    watch_pool.shutdown(wait=True)
    for pr in probes:
        pr.update(watch_res.get(pr["batch"], {}))
    qa_pool.shutdown(wait=True)
    duration = time.perf_counter() - t0

    # ---- final audit: are all acknowledged vectors retrievable once writes have stopped? ----
    audit = None
    if args.mode == "concurrent" and acks:
        time.sleep(2)
        expected = nb + acks[-1]["i1"]
        n_count = col.count()
        missing = []
        chk = [j for j in unique_w if j < acks[-1]["i1"]]
        for i in range(0, len(chk), 200):
            part = chk[i:i + 200]
            res = col.query(query_embeddings=w_vecs[part].tolist(), n_results=5, include=[])
            missing += [j for j, r in zip(part, res["ids"]) if w_ids[j] not in r]
        audit = {"expected_count": expected, "actual_count": n_count,
                 "self_query_missing": len(missing), "self_query_checked": len(chk),
                 "missing_idx_sample": missing[:20],
                 "missing_batches": sorted({next(a["batch"] for a in acks if a["i0"] <= m < a["i1"])
                                            for m in missing})[:20]}

    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "n_baseline": nb, "n_write": n_write, "duration_s": duration,
         "scale_n": args.scale_n, "n_batches": len(batches), "t_write_start": args.pre_s, "t0_wall": t0_wall, "audit": audit}, indent=2))
    for fname, rows in (("acks", acks), ("queries", queries), ("probes", probes), ("qa", qa_log)):
        with (out / f"{fname}.jsonl").open("w") as f:
            for r in sorted(rows, key=lambda r: r.get("t_issue", r.get("t_ack", 0))):
                f.write(json.dumps(r) + "\n")
    print(f"[{args.name}] queries={len(queries)} errors={sum(1 for q in queries if q['error'])} "
          f"batches={len(acks)} duration={duration:.1f}s", flush=True)
    try:
        client.delete_collection(cname)
    except Exception:
        pass
    if emb_dir:
        shutil.rmtree(emb_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
