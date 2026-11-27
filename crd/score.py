"""Offline scoring of one harness run.

Definitions (k = top-k size, t = query issue time):
  G_ack(q,t)   exact top-k over baseline + every vector whose add() returned before t
  G_vis(q,t)   exact top-k over baseline + vectors of batches the probe saw searchable by t
  G_scope      (read_epoch) exact top-k over baseline + batches <= the epoch the query was pinned to
  recall_ack   |R ∩ G_ack| / k          (mid-report CRD ground truth, includes visibility lag)
  recall_vis   |R ∩ G_vis| / k          (indexing delay removed)
  recall_recent  recall restricted to G_ack members acknowledged < RECENT_S before t
CRD itself is computed across runs (idle recall - concurrent recall) in crd/analyze.py.

Failure classes for each member of G_ack missing from R:
  lag_miss     its batch was not yet searchable (probe) -> indexing delay, not inconsistency
  mixed_state  its batch IS searchable and another vector of the same batch IS in R
               (partial application of one write batch)
  ann_miss     everything else (ordinary HNSW approximation error / true miss)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crd.data import load_world

RECENT_S = 2.0


def _jl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def load_vectors(cfg):
    W = load_world(cfg["n_write"], cfg.get("writes", "real"), cfg.get("scale_n", 0))
    return W["vecs"], W["ids"], W["q"], W["nb"]


class Truth:
    """Exact top-k over a candidate set, with tie-aware hit counting.

    Wikipedia revisions repeat chunks, so many vectors have exact twins and the 'true'
    top-k is ambiguous. A returned vector counts as a hit if it is in the candidate set
    and scores >= the k-th best candidate (distance-based recall).
    """
    EPS = 1e-6

    def __init__(self, scores, cand, k):
        self.cand_set = None
        self.scores, self.cand = scores, cand
        sub = scores[cand]
        top = np.argpartition(-sub, min(k, len(sub)) - 1)[:k]
        self.set = set(cand[top].tolist())
        self.thr = float(sub[top].min())
        self.k = k

    def hits(self, R):
        if self.cand_set is None:
            self.cand_set = set(self.cand.tolist())
        return sum(1 for r in R if r in self.cand_set and self.scores[r] >= self.thr - self.EPS)

    def hit_rows(self, R):
        if self.cand_set is None:
            self.cand_set = set(self.cand.tolist())
        return {r for r in R if r in self.cand_set and self.scores[r] >= self.thr - self.EPS}


def topk(scores, mask_n, extra_rows, k):
    """Truth over rows [0,mask_n) ∪ extra_rows."""
    cand = np.concatenate([np.arange(mask_n), extra_rows]).astype(int) if len(extra_rows) else np.arange(mask_n)
    return Truth(scores, cand, k)


def score_run(run_dir):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    acks, queries, probes = (_jl(run_dir / f) for f in ("acks.jsonl", "queries.jsonl", "probes.jsonl"))
    k, nb, idle = cfg["k"], cfg["n_baseline"], cfg["mode"] == "idle"
    V, ids, Q, _ = load_vectors(cfg)
    row_of = {cid: i for i, cid in enumerate(ids)}
    batch_of_row = np.full(len(ids), -1)
    for a in acks:
        batch_of_row[nb + a["i0"]: nb + a["i1"]] = a["batch"]
    ack_by_batch = {a["batch"]: a for a in acks}
    vis = {p["batch"]: (np.inf if p["t_visible"] is None else p["t_visible"]) for p in probes}
    rows = []
    pre = cfg.get("pre_s", 0.0)
    last_ack = acks[-1]["t_ack"] if acks else 0.0

    def phase_of(t):
        if idle:
            return "idle"
        return "A" if t < pre else ("B" if t <= last_ack else ("C" if t > last_ack + 3.0 else "T"))

    for q in queries:
        if q["error"]:
            rows.append({"qid": q["qid"], "rep": q["rep"], "error": True, "latency_ms": q["latency_ms"],
                         "t_issue": q["t_issue"], "phase": phase_of(q["t_issue"]), "src": q.get("src")})
            continue
        t = q.get("t_start", q["t_issue"])  # when the query began executing (after any lock wait)
        s = V @ Q[q["src"]]
        R = {row_of[i] for i in q["ids"] if i in row_of}
        if idle:
            G = topk(s, len(ids), np.array([], int), k)
            rows.append({"qid": q["qid"], "rep": q["rep"], "error": False, "t_issue": t,
                         "latency_ms": q["latency_ms"], "kind": q["kind"], "src": q["src"],
                         "n_acked": cfg["n_write"], "phase": "idle", "recall_ack": G.hits(R) / k})
            continue
        acked = [a for a in acks if a["t_ack"] < t]
        extra = (np.arange(nb, nb + acked[-1]["i1"]) if acked else np.array([], int))
        G = topk(s, nb, extra, k)
        seen = [a for a in acked if vis.get(a["batch"], np.inf) <= t]
        extra_v = (np.concatenate([np.arange(nb + a["i0"], nb + a["i1"]) for a in seen])
                   if seen else np.array([], int))
        Gv = topk(s, nb, extra_v, k)
        recent_rows = {g for g in G.set if g >= nb and t - ack_by_batch[batch_of_row[g]]["t_ack"] < RECENT_S}
        n_miss = {"lag_miss": 0, "mixed_state": 0, "ann_miss": 0}
        returned_batches = {batch_of_row[r] for r in R if r >= nb}
        for g in G.set - G.hit_rows(R):
            b = batch_of_row[g] if g >= nb else -1
            if b >= 0 and vis.get(b, np.inf) > t:
                n_miss["lag_miss"] += 1
            elif b >= 0 and b in returned_batches:
                n_miss["mixed_state"] += 1
            else:
                n_miss["ann_miss"] += 1
        # dirty reads: returned vectors whose batch had not been acknowledged yet
        unacked_ret = sum(1 for r in R if r >= nb and ack_by_batch[batch_of_row[r]]["t_ack"] >= t)
        row = {"qid": q["qid"], "rep": q["rep"], "error": False, "t_issue": t, "t_return": q["t_return"],
               "latency_ms": q["latency_ms"], "kind": q["kind"], "src": q["src"], "phase": phase_of(t),
               "n_acked": int(acked[-1]["i1"]) if acked else 0,
               "recall_ack": G.hits(R) / k, "recall_vis": Gv.hits(R) / k,
               "recall_recent": (len(G.hit_rows(R) & recent_rows) / len(recent_rows)) if recent_rows else np.nan,
               "n_recent_gold": len(recent_rows), "unacked_returned": unacked_ret, **n_miss}
        if cfg["mitigation"] == "read_epoch":
            ep = q["epoch"]
            ep_batches = [a for a in acks if a["epoch"] <= ep]
            extra_e = np.arange(nb, nb + ep_batches[-1]["i1"]) if ep_batches else np.array([], int)
            Ge = topk(s, nb, extra_e, k)
            row["recall_scope"] = Ge.hits(R) / k
            row["staleness_s"] = (t - ack_by_batch[ep - 1]["t_ack"]) if ep >= 1 else t
        rows.append(row)
    df = pd.DataFrame(rows, columns=None if rows else ["error", "latency_ms", "recall_ack", "phase", "kind", "src"])
    # repeated-query consistency: rep0 vs rep1 of the same qid
    pairs = {}
    for q in queries:
        if not q["error"]:
            pairs.setdefault(q["qid"], {})[q["rep"]] = q
    n_pair = n_diff = n_diff_static = 0
    for qid, d in pairs.items():
        if 0 in d and 1 in d:
            n_pair += 1
            if d[0]["ids"] != d[1]["ids"]:
                n_diff += 1
                if not any(d[0]["t_issue"] < a["t_ack"] < d[1]["t_return"] for a in acks):
                    n_diff_static += 1
    lat = df["latency_ms"].dropna().astype(float)
    nan = float("nan")
    summ = {"run": run_dir.name, "n_queries": int(len(df)), "n_errors": int(df["error"].astype(bool).sum()),
            "latency_ms_p50": float(lat.quantile(.5)) if len(lat) else nan,
            "latency_ms_p95": float(lat.quantile(.95)) if len(lat) else nan,
            "latency_ms_mean": float(lat.mean()) if len(lat) else nan, "pairs": n_pair, "pairs_differ": n_diff,
            "pairs_differ_no_concurrent_ack": n_diff_static}
    ok = df[~df["error"].astype(bool)]
    summ["recall_ack"] = float(ok["recall_ack"].mean()) if len(ok) else nan
    if not idle:
        for ph in "ABC":
            allp = df[df.phase == ph]
            if len(allp):
                summ[f"err_rate_{ph}"] = float(allp["error"].astype(bool).mean())
            d = ok[ok.phase == ph]
            if len(d):
                summ[f"recall_{ph}"] = float(d["recall_ack"].mean())
                summ[f"lat_p95_{ph}"] = float(d["latency_ms"].quantile(.95))
                summ[f"n_{ph}"] = int(len(d))
        if "recall_A" in summ and "recall_B" in summ:
            # paired by source query so the comparison uses the same queries in both phases
            a = ok[ok.phase == "A"].groupby("src")["recall_ack"].mean()
            b = ok[ok.phase == "B"].groupby("src")["recall_ack"].mean()
            common = a.index.intersection(b.index)
            summ["degradation_AB_paired"] = float((a[common] - b[common]).mean()) if len(common) else None
            summ["n_paired_src"] = int(len(common))
        for c in ("recall_vis", "recall_recent", "recall_scope", "staleness_s",
                  "lag_miss", "mixed_state", "ann_miss", "unacked_returned"):
            if c in ok:
                summ[c] = float(ok[c].mean())
        vl = [p["t_visible"] - p["t_ack"] for p in probes if p["t_visible"] is not None]
        summ["visibility_lag_ms_p50"] = float(np.quantile(vl, .5) * 1000) if vl else None
        summ["visibility_lag_ms_p95"] = float(np.quantile(vl, .95) * 1000) if vl else None
        summ["visibility_lag_ms_max"] = float(max(vl) * 1000) if vl else None
        summ["batches_never_visible"] = sum(p["t_visible"] is None and not p.get("unprobeable") for p in probes)
        cp = [p for p in probes if "flickers" in p]
        if cp:
            summ["flickers"] = int(sum(p["flickers"] for p in cp))
            summ["watch_polls"] = int(sum(p["watch_polls"] for p in cp))
            def leads(first):  # t_query_visible - t_get_visible, ms, for batches whose polling order == `first`
                return [(p["t_visible"] - p["t_get_visible"]) * 1000 for p in cp
                        if p["t_visible"] is not None and p.get("t_get_visible") is not None
                        and p.get("query_polled_first") == first]
            lq, lg = leads(True), leads(False)
            # call-order bias has opposite signs in the two groups; a true storage-path lead has the same sign
            summ["query_minus_get_ms_p50_query_first"] = float(np.quantile(lq, .5)) if lq else None
            summ["query_minus_get_ms_p50_get_first"] = float(np.quantile(lg, .5)) if lg else None
            if lq and lg:  # unbiased lead: the order bias is +delta in one group and -delta in the other
                summ["query_minus_get_ms_debiased"] = float((np.quantile(lq, .5) + np.quantile(lg, .5)) / 2)
            both = lq + lg
            summ["query_minus_get_ms_abs_p95"] = float(np.quantile(np.abs(both), .95)) if both else None
        summ["batches_unprobeable"] = sum(bool(p.get("unprobeable")) for p in probes)
        if acks:
            summ["write_throughput_vps"] = cfg["n_write"] / max(acks[-1]["t_ack"] - cfg.get("pre_s", 0.0), 1e-9)
            lat_w = [a["t_ack"] - a["t_lock_acquired"] for a in acks]
            summ["write_latency_ms_p50"] = float(np.quantile(lat_w, .5) * 1000)
            summ["write_latency_ms_p95"] = float(np.quantile(lat_w, .95) * 1000)
            summ["freshness_ms_mean"] = float(np.mean([a["t_ack"] - a.get("t_arrival", a["t_due"]) for a in acks]) * 1000)
            summ["freshness_ms_p95"] = float(np.quantile([a["t_ack"] - a.get("t_arrival", a["t_due"]) for a in acks], .95) * 1000)
            summ["write_wait_ms_p95"] = float(np.quantile([a["t_lock_acquired"] - a["t_issue"] for a in acks], .95) * 1000)
    df.to_csv(run_dir / "per_query.csv", index=False)
    (run_dir / "score.json").write_text(json.dumps(summ, indent=2))
    return summ


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(score_run(p), indent=2))
