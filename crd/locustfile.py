"""Locust query load against the Chroma collection that crd.harness is writing to.

Driven by crd/locust_run.py (env: LOCUST_COLLECTION, LOCUST_OUT, LOCUST_SEED, LOCUST_N_FIXED).
Same workload as the ABA experiment: a fixed set of baseline queries, cycled in order,
top-10 cosine search. Every request is also logged with wall-clock times and returned IDs so
the standard scorer can compute recall; Locust itself provides the latency/throughput stats.
"""
import json
import os
import random
import threading
import time

import chromadb
import httpx
import numpy as np
from locust import User, constant_throughput, events, task

HOST, PORT = os.getenv("CHROMA_HOST", "localhost"), int(os.getenv("CHROMA_PORT", "8001"))
COLLECTION = os.environ["LOCUST_COLLECTION"]
OUT = os.environ["LOCUST_OUT"]
SEED = int(os.getenv("LOCUST_SEED", "0"))
Q = np.load("artifacts/baseline_qvecs.npy")
FIXED = random.Random(f"fixed-{SEED}").sample(range(len(Q)), min(int(os.getenv("LOCUST_N_FIXED", "200")), len(Q)))
LOG, LOCK, COUNTER = [], threading.Lock(), {"n": 0}


class ChromaQueryUser(User):
    wait_time = constant_throughput(float(os.getenv("LOCUST_PER_USER_QPS", "15")))

    def on_start(self):
        c = chromadb.HttpClient(host=HOST, port=PORT)
        c._server._session.timeout = httpx.Timeout(120, connect=10)
        self.col = c.get_collection(COLLECTION, embedding_function=None)

    @task
    def search(self):
        with LOCK:
            idx = COUNTER["n"]
            COUNTER["n"] += 1
        src = FIXED[idx % len(FIXED)]
        t_issue, err, ids, error_obj = time.time(), None, [], None
        try:
            ids = self.col.query(query_embeddings=[Q[src].tolist()], n_results=10, include=[])["ids"][0]
        except Exception as exc:
            err, error_obj = repr(exc)[:200], exc
        t_ret = time.time()
        events.request.fire(request_type="chroma", name="query", response_time=(t_ret - t_issue) * 1000,
                            response_length=len(ids), exception=error_obj, context={})
        with LOCK:
            LOG.append({"src": src, "t_issue_wall": t_issue, "t_return_wall": t_ret, "ids": ids, "error": err})


@events.test_stop.add_listener
def dump(environment, **_):
    with open(OUT, "w") as f:
        for r in LOG:
            f.write(json.dumps(r) + "\n")
