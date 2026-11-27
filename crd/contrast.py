"""Contrast experiment: the same ABA design against raw hnswlib (no write buffering).

Why: Chroma places new writes in a searchable buffer before they are merged into the HNSW graph, which
may be why concurrent writes did not hurt it. hnswlib inserts directly into the live graph, so it is the
"simple embedded runtime" case the proposal worried about. Same fixed queries, same decoy writes, same scorer.

  python -m crd.contrast --name contrast_r5000_b512_seed0 --rate 5000 --batch 512 [--lock]
--lock wraps inserts and searches in the reader/writer lock (the write-lock mitigation).
Query errors (e.g. hnswlib raising because a search found < k neighbours mid-insert) are logged, never hidden.
"""
import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hnswlib
import numpy as np

from crd.data import load_world
from crd.rwlock import RWLock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--rate", type=float, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--n-write", type=int, default=12000)
    ap.add_argument("--qps", type=float, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n-fixed", type=int, default=200)
    ap.add_argument("--pre-s", type=float, default=8)
    ap.add_argument("--post-s", type=float, default=8)
    ap.add_argument("--ef-search", type=int, default=50)
    ap.add_argument("--writer-threads", type=int, default=2)
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs_crd")
    a = ap.parse_args()

    W = load_world(a.n_write, "decoy")
    nb, nb_real, n_write = W["nb"], W["nb_real"], W["n_write"]
    w_vecs, q_all, ids = W["w_vecs"], W["q"], W["ids"]
    index = hnswlib.Index(space="cosine", dim=W["vecs"].shape[1])
    index.init_index(max_elements=nb + n_write, ef_construction=100, M=16, random_seed=100 + a.seed)
    index.set_ef(a.ef_search)
    index.add_items(W["b_vecs"], np.arange(nb), num_threads=4)
    time.sleep(1)

    batches = [(b, s, min(s + a.batch, n_write)) for b, s in enumerate(range(0, n_write, a.batch))]
    fixed = random.Random(f"fixed-{a.seed}").sample(range(nb_real), min(a.n_fixed, nb_real))
    lock, state = RWLock(), {"stop": False}
    glock, loglock, counter = threading.Lock(), threading.Lock(), {"n": 0}
    acks, queries, probes = [], [], []
    t0 = time.perf_counter()

    def search(vec, k):
        if a.lock:
            with lock.read():
                return index.knn_query(vec.reshape(1, -1), k=k)[0][0]
        return index.knn_query(vec.reshape(1, -1), k=k)[0][0]

    def writer():
        for b, s, e in batches:
            due = t0 + a.pre_s + s / a.rate
            time.sleep(max(0, due - time.perf_counter()))
            t_issue = time.perf_counter()
            if a.lock:
                with lock.write():
                    t_in = time.perf_counter()
                    index.add_items(w_vecs[s:e], np.arange(nb + s, nb + e), num_threads=a.writer_threads)
            else:
                t_in = t_issue
                index.add_items(w_vecs[s:e], np.arange(nb + s, nb + e), num_threads=a.writer_threads)
            t_ack = time.perf_counter()
            with loglock:
                acks.append({"batch": b, "i0": s, "i1": e, "epoch": b + 1, "t_due": due - t0, "t_arrival": due - t0,
                             "t_issue": t_issue - t0, "t_lock_acquired": t_in - t0, "t_ack": t_ack - t0})
            pool.submit(probe, b, s, e, t_ack)
        state["writer_done"] = time.perf_counter()

    def probe(b, s, e, t_ack):
        samples = sorted({s, (s + e) // 2, e - 1})
        seen, polls = {}, 0
        while time.perf_counter() - t_ack < 5 and len(seen) < len(samples):
            for j in samples:
                if j in seen:
                    continue
                try:
                    if nb + j in set(index.knn_query(w_vecs[j].reshape(1, -1), k=5)[0][0].tolist()):
                        seen[j] = time.perf_counter()
                except RuntimeError:
                    pass  # a search can fail mid-insert; keep polling
            polls += 1
        t_vis = max(seen.values()) if len(seen) == len(samples) else None
        with loglock:
            probes.append({"batch": b, "t_ack": t_ack - t0, "polls": polls,
                           "t_visible": None if t_vis is None else t_vis - t0})

    def worker(wid):
        interval = a.workers / a.qps
        nxt = t0 + wid * interval / a.workers
        qn = 0
        while not state["stop"]:
            time.sleep(max(0, nxt - time.perf_counter()))
            nxt += interval
            if state["stop"]:
                break
            with glock:
                idx = counter["n"]
                counter["n"] += 1
            src = fixed[idx % len(fixed)]
            t_issue = time.perf_counter()
            try:
                if a.lock:
                    with lock.read():
                        t_in = time.perf_counter()
                        labels = index.knn_query(q_all[src].reshape(1, -1), k=a.k)[0][0]
                else:
                    t_in = t_issue
                    labels = index.knn_query(q_all[src].reshape(1, -1), k=a.k)[0][0]
                res, err = [ids[int(i)] for i in labels], None
            except Exception as exc:
                t_in, res, err = t_issue, [], repr(exc)[:160]
            t_ret = time.perf_counter()
            with loglock:
                queries.append({"qid": f"{wid}-{qn}", "rep": 0, "src": src, "kind": "fixed", "t_issue": t_issue - t0,
                                "t_start": t_in - t0, "t_return": t_ret - t0, "latency_ms": (t_ret - t_issue) * 1000,
                                "epoch": 0, "ids": res, "error": err})
            qn += 1

    pool = ThreadPoolExecutor(max_workers=4)
    threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(a.workers)]
    threads.append(threading.Thread(target=writer, daemon=True))
    [t.start() for t in threads]
    while "writer_done" not in state:
        time.sleep(0.05)
    time.sleep(a.post_s)
    state["stop"] = True
    [t.join(timeout=15) for t in threads]
    pool.shutdown(wait=True)

    # final audit: every acknowledged vector present and retrievable once writes have stopped
    time.sleep(1)
    count = index.get_current_count()
    missing = sum(1 for j in range(0, n_write, 7)
                  if nb + j not in set(index.knn_query(w_vecs[j].reshape(1, -1), k=5)[0][0].tolist()))
    audit = {"expected_count": nb + acks[-1]["i1"], "actual_count": count, "self_query_missing": missing,
             "self_query_checked": len(range(0, n_write, 7))}
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        "name": a.name, "engine": "hnswlib", "mode": "concurrent", "mitigation": "write_lock" if a.lock else "none",
        "writes": "decoy", "targets": "baseline", "rate": a.rate, "batch": a.batch, "n_write": n_write,
        "n_baseline": nb, "k": a.k, "qps": a.qps, "seed": a.seed, "ef_search": a.ef_search, "sync_threshold": 0,
        "pre_s": a.pre_s, "post_s": a.post_s, "scale_n": 0, "audit": audit, "writer_threads": a.writer_threads,
        "n_batches": len(batches)}, indent=2))
    for fname, rows in (("acks", acks), ("queries", queries), ("probes", probes)):
        with (out / f"{fname}.jsonl").open("w") as f:
            for r in sorted(rows, key=lambda r: r.get("t_issue", r.get("t_ack", 0))):
                f.write(json.dumps(r) + "\n")
    errs = sum(1 for q in queries if q["error"])
    print(f"[{a.name}] queries={len(queries)} errors={errs} batches={len(acks)} count={count}/{audit['expected_count']}", flush=True)


if __name__ == "__main__":
    main()
