"""System-level report for a real Spark end-to-end run (crd.e2e).

  python -m crd.e2e_report e2e-01 [e2e-02 ...]
Shows (1) where the real pipeline sits on the write-pressure axis (embedding-bound rate, write burst
duration, duty cycle) and (2) retrieval quality / latency for queries that overlapped a Spark write
burst versus queries that did not (paired by source query).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crd.score import load_vectors, topk


def report(rid):
    run, spark = Path("runs_crd") / rid, Path("runs") / rid
    cfg = json.loads((run / "config.json").read_text())
    acks = [json.loads(l) for l in (run / "acks.jsonl").read_text().splitlines()]
    pq = pd.read_csv(run / "per_query.csv")
    pq = pq[~pq["error"].astype(bool)]
    ql = {}
    for l in (run / "queries.jsonl").read_text().splitlines():
        q = json.loads(l)
        ql[q["qid"]] = q
    pq["t_return"] = [ql[i]["t_return"] for i in pq["qid"]]
    wins = [(a["t_issue"], a["t_ack"]) for a in acks]
    pq["in_write"] = [any(s < tr and e > ti for s, e in wins) for ti, tr in zip(pq["t_issue"], pq["t_return"])]
    batches = [json.loads(p.read_text()) for p in sorted((spark / "batches").glob("*.json"))]
    inc = [b for b in batches if b["batch_id"] >= len(batches) - len(acks)]
    out = {"run": rid, "spark_batches_streamed": len(acks), "vectors_streamed": cfg["n_write"]}
    out["embed_rate_vps_mean"] = float(np.mean([b["n_vectors"] / b["embed_s"] for b in inc])) if inc else None
    out["write_burst_s_mean"] = float(np.mean([a["t_ack"] - a["t_issue"] for a in acks]))
    out["write_burst_vps_while_writing"] = float(np.mean([(a["i1"] - a["i0"]) / max(a["t_ack"] - a["t_issue"], 1e-9) for a in acks]))
    span = acks[-1]["t_ack"] - acks[0]["t_due"]
    out["pipeline_vps_overall"] = cfg["n_write"] / span
    out["write_duty_cycle"] = sum(e - s for s, e in wins) / span
    w, nw = pq[pq.in_write], pq[~pq.in_write & pq.phase.isin(["B"])]
    out["queries_in_write_window"], out["queries_outside_B"] = int(len(w)), int(len(nw))
    for name, d in (("in_write", w), ("outside_write_in_B", nw), ("A_before", pq[pq.phase == "A"]), ("C_after", pq[pq.phase == "C"])):
        if len(d):
            out[f"recall_{name}"] = float(d["recall_ack"].mean())
            out[f"lat_p50_{name}"] = float(d["latency_ms"].median())
            out[f"lat_p95_{name}"] = float(d["latency_ms"].quantile(.95))
    if len(w):
        a = pq[pq.phase == "A"].groupby("src")["recall_ack"].mean()
        b = w.groupby("src")["recall_ack"].mean()
        c = a.index.intersection(b.index)
        out["paired_recall_A_minus_inwrite"] = float((a[c] - b[c]).mean()) if len(c) else None
        out["paired_n_src"] = int(len(c))
    # Read-uncommitted analysis. Spark acknowledges a whole micro-batch only after its LAST chunk call,
    # but vectors from earlier chunk calls are searchable sooner. A query during a burst may therefore
    # legitimately return vectors that are not yet "acknowledged". Compare strict ground truth (acked only)
    # with an optimistic one that also includes the in-flight batch.
    V, ids, Q, nb = load_vectors(cfg)
    row = {c: i for i, c in enumerate(ids)}
    rec = []
    for q in ql.values():
        if q["error"]:
            continue
        flying = [a for a in acks if a["t_issue"] < q["t_return"] and a["t_ack"] > q["t_issue"]]
        if not flying:
            continue
        s = V @ Q[q["src"]]
        R = {row[i] for i in q["ids"] if i in row}
        done = [a for a in acks if a["t_ack"] < q["t_issue"]]
        lo = nb + (done[-1]["i1"] if done else 0)
        hi = nb + max(a["i1"] for a in flying)
        k = cfg["k"]
        rec.append({"strict": topk(s, nb, np.arange(nb, lo), k).hits(R) / k,
                    "optimistic": topk(s, nb, np.arange(nb, hi), k).hits(R) / k,
                    "inflight_returned": sum(1 for r in R if lo <= r < hi)})
    if rec:
        d = pd.DataFrame(rec)
        out["inwrite_recall_strict"] = float(d.strict.mean())
        out["inwrite_recall_optimistic"] = float(d.optimistic.mean())
        out["inwrite_queries_seeing_uncommitted"] = float((d.inflight_returned > 0).mean())
        out["inwrite_recall_strict_no_uncommitted"] = float(d[d.inflight_returned == 0].strict.mean()) \
            if (d.inflight_returned == 0).any() else None
        out["inwrite_n"] = int(len(d))
    return out


if __name__ == "__main__":
    rows = [report(r) for r in sys.argv[1:]]
    df = pd.DataFrame(rows).set_index("run").T
    print(df.to_string(float_format=lambda x: f"{x:.4g}"))
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/e2e_report.csv")
