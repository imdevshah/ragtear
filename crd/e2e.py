"""True end-to-end run: Kafka -> Spark Structured Streaming -> embeddings -> Chroma, with queries concurrent.

  python -m crd.e2e --run-id e2e-01 --rate 20 --limit 600
Phases (ABA):  A = queries before any streaming, B = incremental records published to Kafka while Spark
commits micro-batches, C = after the stream drains. Ground truth comes from the pipeline's own batch
records (runs/<id>/batches/*.json: vector ids + commit wall time), not from the harness.
The baseline split is loaded by Spark itself (--available-now) so the whole index is pipeline-written.
Output: runs_crd/<run-id>/{config,acks,queries,probes}.jsonl|json in the standard scoring schema.
"""
import argparse
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import chromadb
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DC = ["docker", "compose"]


def sh(cmd, **kw):
    return subprocess.run(cmd, cwd=ROOT, text=True, **kw)


def load_ids():
    ids = []
    for n in ("baseline", "incremental"):
        ids += json.loads((ROOT / "artifacts" / f"{n}_meta.json").read_text())["ids"]
    return ids


def read_batches(run_root):
    out = []
    for p in sorted((run_root / "batches").glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            pass  # file being replaced atomically; next poll sees it
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--rate", type=float, default=20, help="Kafka records/s (~6.6 vectors per record)")
    ap.add_argument("--limit", type=int, default=600, help="incremental records to stream")
    ap.add_argument("--max-offsets", type=int, default=200)
    ap.add_argument("--trigger-seconds", type=int, default=2)
    ap.add_argument("--qps", type=float, default=30)
    ap.add_argument("--pre-s", type=float, default=15)
    ap.add_argument("--post-s", type=float, default=20)
    ap.add_argument("--n-fixed", type=int, default=200)
    ap.add_argument("--out", default="runs_crd")
    a = ap.parse_args()
    rid = a.run_id
    topic, collection = f"wiki-edits-{rid}", f"wiki_{rid}"
    run_root = ROOT / "runs" / rid
    common = ["--run-id", rid, "--max-offsets", str(a.max_offsets), "--trigger-seconds", str(a.trigger_seconds)]

    sh(DC + ["up", "-d", "--wait", "kafka", "chroma"], check=True)
    # 1. baseline loaded by Spark itself
    sh(DC + ["run", "--rm", "--no-deps", "--entrypoint", "python", "stream-job", "wiki_producer.py", "replay",
             "--file", "data/task1-5000-split/baseline.jsonl", "--topic", topic, "--rate", "500"], check=True)
    sh(DC + ["run", "--rm", "--no-deps", "stream-job", *common, "--available-now"], check=True)
    # 2. continuous stream job in the background
    sh(["docker", "rm", "-f", "e2e-stream"], capture_output=True)
    sh(DC + ["run", "-d", "--no-deps", "--name", "e2e-stream", "stream-job", *common], check=True,
       capture_output=True)
    while not (run_root / "checkpoint").exists():
        time.sleep(1)
    time.sleep(15)  # Spark/Kafka connector warm-up

    ids = load_ids()
    row_of = {c: i for i, c in enumerate(ids)}
    nb = len(json.loads((ROOT / "artifacts/baseline_meta.json").read_text())["ids"])
    nb_batches = len(read_batches(run_root))  # baseline batches already committed
    qv = np.load(ROOT / "artifacts/baseline_qvecs.npy")
    fixed = random.Random("fixed-0").sample(range(nb), min(a.n_fixed, nb))
    client = chromadb.HttpClient(host="localhost", port=8001)
    client._server._session.timeout = httpx.Timeout(120, connect=10)
    col = client.get_collection(collection, embedding_function=None)

    queries, lock, stop, counter = [], threading.Lock(), threading.Event(), {"n": 0}
    t0 = time.time()

    def worker(w, workers=4):
        interval = workers / a.qps
        nxt = t0 + w * interval / workers
        while not stop.is_set():
            time.sleep(max(0, nxt - time.time()))
            nxt += interval
            with lock:
                idx = counter["n"]
                counter["n"] += 1
            src = fixed[idx % len(fixed)]
            ts = time.time()
            try:
                res, err = col.query(query_embeddings=[qv[src].tolist()], n_results=10, include=[])["ids"][0], None
            except Exception as exc:
                res, err = [], repr(exc)[:200]
            tr = time.time()
            with lock:
                queries.append({"qid": f"e{idx}", "rep": 0, "src": src, "kind": "fixed", "t_issue": ts - t0,
                                "t_start": ts - t0, "t_return": tr - t0, "latency_ms": (tr - ts) * 1000,
                                "epoch": 0, "ids": res, "error": err})

    threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(4)]
    for t in threads:
        t.start()
    time.sleep(a.pre_s)  # phase A
    t_publish = time.time()
    sh(DC + ["run", "--rm", "--no-deps", "--entrypoint", "python", "stream-job", "wiki_producer.py", "replay",
             "--file", "data/task1-5000-split/incremental.jsonl", "--topic", topic, "--rate", str(a.rate),
             "--limit", str(a.limit)], check=True)
    # wait for Spark to drain: no new batch for 100 s (a batch takes ~40 s to embed)
    last_n, last_change = -1, time.time()
    while time.time() - last_change < 100:
        n = len(read_batches(run_root))
        if n != last_n:
            last_n, last_change = n, time.time()
        time.sleep(2)
    time.sleep(a.post_s)  # phase C
    stop.set()
    for t in threads:
        t.join(timeout=10)
    sh(["docker", "rm", "-f", "e2e-stream"], capture_output=True)

    # 3. convert pipeline batch records into the standard scoring schema
    batches = [b for b in read_batches(run_root) if b["batch_id"] >= nb_batches and b["n_vectors"]]
    acks = []
    for b in batches:
        idx = sorted(row_of[v] - nb for v in b["vector_ids"] if row_of.get(v, -1) >= nb)
        if not idx:
            continue
        acks.append({"batch": len(acks), "i0": idx[0], "i1": idx[-1] + 1, "epoch": len(acks) + 1,
                     "t_due": b["t_start_wall_ns"] / 1e9 - t0, "t_issue": b["t_write_start_wall_ns"] / 1e9 - t0,
                     "t_lock_acquired": b["t_write_start_wall_ns"] / 1e9 - t0,
                     "t_ack": b["t_commit_wall_ns"] / 1e9 - t0})
    acks.sort(key=lambda x: x["t_ack"])
    for i, x in enumerate(acks):
        x["batch"], x["epoch"] = i, i + 1
    n_write = acks[-1]["i1"] if acks else 0
    contiguous = all(acks[i]["i1"] >= acks[i + 1]["i0"] for i in range(len(acks) - 1))
    out = ROOT / a.out / rid
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"name": rid, "mode": "concurrent", "mitigation": "none", "writes": "real", "targets": "baseline",
           "rate": a.rate, "batch": a.max_offsets, "n_write": n_write, "n_baseline": nb, "k": 10, "qps": a.qps,
           "seed": 0, "ef_search": 50, "sync_threshold": 1000, "pre_s": t_publish - t0, "post_s": a.post_s,
           "e2e": True, "spark_batches": len(acks), "ack_ranges_contiguous": contiguous, "audit": None,
           "n_fixed": a.n_fixed, "p_recent": 0, "p_pair": 0}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "acks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in acks))
    (out / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in sorted(queries, key=lambda q: q["t_issue"])))
    (out / "probes.jsonl").write_text("")
    sys.path.insert(0, str(ROOT))
    from crd.score import score_run
    s = score_run(out)
    print(json.dumps({k: s.get(k) for k in ("n_queries", "n_errors", "recall_A", "recall_B", "recall_C",
                                            "degradation_AB_paired", "lat_p95_A", "lat_p95_B",
                                            "write_throughput_vps")}, indent=2))
    print("spark batches:", len(acks), "contiguous:", contiguous, "vectors streamed:", n_write)


if __name__ == "__main__":
    main()
