"""Matched static control for the hnswlib contrast.

In the contrast runs recall drifts down as decoys accumulate and stays down after writes stop (phase C),
so phase A is not a matched control: the decoys change how navigable the graph is. This rebuilds each run's
index WITHOUT concurrent queries (same parameters, seed, batch order and insert threads), pausing at
checkpoints to run the same fixed queries. Each concurrent query is then compared with the static index at
the same content (interpolated at its acknowledged write count).

  concurrency_effect = static_recall(at the query's n_acked) - concurrent_recall   (> 0 means degradation)
Usage: python -m crd.contrast_static [runs...]   (default: every runs_crd/hnswlib*)
"""
import json
import random
import sys
from pathlib import Path

import hnswlib
import numpy as np
import pandas as pd

from crd.data import load_world
from crd.score import Truth

N_CHECKPOINTS = 9


def static_curve(cfg):
    W = load_world(cfg["n_write"], "decoy")
    nb, nb_real, n_write = W["nb"], W["nb_real"], W["n_write"]
    V, Q, w = W["vecs"], W["q"], W["w_vecs"]
    fixed = random.Random(f"fixed-{cfg['seed']}").sample(range(nb_real), min(200, nb_real))
    batch = cfg["batch"]
    marks = sorted({min(n_write, int(round(x / batch)) * batch) for x in np.linspace(0, n_write, N_CHECKPOINTS)})
    ix = hnswlib.Index(space="cosine", dim=V.shape[1])
    ix.init_index(max_elements=nb + n_write, ef_construction=100, M=16, random_seed=100 + cfg["seed"])
    ix.set_ef(cfg["ef_search"])
    ix.add_items(W["b_vecs"], np.arange(nb), num_threads=4)
    curve, done = {}, 0
    for m in marks:
        while done < m:  # insert in the same batches the concurrent writer used
            e = min(done + batch, n_write)
            ix.add_items(w[done:e], np.arange(nb + done, nb + e), num_threads=cfg.get("writer_threads", 2))
            done = e
        for src in fixed:
            labels = ix.knn_query(Q[src].reshape(1, -1), k=cfg["k"])[0][0]
            truth = Truth(V @ Q[src], np.arange(nb + m), cfg["k"])
            curve.setdefault(src, []).append((m, truth.hits(set(int(l) for l in labels)) / cfg["k"]))
    return curve


def analyse(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    curve = static_curve(cfg)
    pq = pd.read_csv(run / "per_query.csv")
    pq = pq[~pq["error"].astype(bool)]
    out = {"run": run.name, "lock": cfg["mitigation"] == "write_lock", "rate": cfg["rate"], "batch": cfg["batch"],
           "seed": cfg["seed"]}
    for ph in ("A", "B", "C"):
        d = pq[pq.phase == ph]
        if d.empty:
            continue
        n = d["n_acked"] if ph == "B" else (0 if ph == "A" else cfg["n_write"])
        ns = n if ph == "B" else [n] * len(d)
        static = [np.interp(k, *zip(*curve[s])) for s, k in zip(d["src"], ns)]
        out[f"concurrent_{ph}"] = float(d["recall_ack"].mean())
        out[f"static_{ph}"] = float(np.mean(static))
        out[f"effect_{ph}"] = float(np.mean(np.array(static) - d["recall_ack"].to_numpy()))
    s = json.loads((run / "score.json").read_text())
    out["err_rate_B"] = s.get("err_rate_B")
    out["n_errors"] = s.get("n_errors")
    out["n_B"] = s.get("n_B")
    return out


if __name__ == "__main__":
    runs = sys.argv[1:] or sorted(str(p) for p in Path("runs_crd").glob("hnswlib*") if (p / "score.json").exists())
    df = pd.DataFrame([analyse(r) for r in runs])
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/contrast_per_run.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.round(4).to_string(index=False))
