"""Aggregate scored runs into tables (with 95% CIs across seeds) and plots.

  results/aba.csv      pure degradation (ABA decoy design): recall A vs B vs C, paired difference
  results/vis.csv      indexing delay: visibility lag percentiles, with / without query load
  results/natural.csv  CRD decomposed:  CRD = lag component + inconsistency component
                         lag          = recall_vis - recall_ack
                         inconsistency= idle_matched - recall_vis
  results/mitig.csv    mitigation trade-off table
Usage: python -m crd.analyze [--runs runs_crd] [--out results]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def ci(x):
    x = np.asarray([v for v in x if v is not None and v == v], float)
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) < 2:
        return float(x.mean()), np.nan
    return float(x.mean()), float(stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def collect(runs):
    rows = []
    for d in sorted(Path(runs).iterdir()):
        if not (d / "score.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        s = json.loads((d / "score.json").read_text())
        audit = cfg.get("audit") or {}
        rows.append({"run": d.name, "dir": str(d), "mode": cfg["mode"], "writes": cfg["writes"],
                     "targets": cfg["targets"], "mitigation": cfg["mitigation"], "rate": cfg["rate"],
                     "batch": cfg["batch"], "ef": cfg["ef_search"], "sync": cfg["sync_threshold"],
                     "qps": cfg["qps"], "seed": cfg["seed"], "n_write": cfg["n_write"], "pace": cfg.get("pace_size") if cfg["mitigation"] == "paced" else 0,
                     "scale_n": cfg.get("scale_n", 0), "embedded": bool(cfg.get("embedded", False)),
                     "audit_missing": audit.get("self_query_missing"),
                     "audit_count_ok": (audit.get("expected_count") == audit.get("actual_count")) if audit else None,
                     **s})
    return pd.DataFrame(rows)


def agg(df, keys, cols):
    out = []
    for key, g in df.groupby(keys, dropna=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)), n_seeds=len(g))
        for c in cols:
            if c in g:
                m, h = ci(g[c])
                row[c], row[c + "_ci"] = m, h
        out.append(row)
    return pd.DataFrame(out)


def idle_curve(df):
    """mean idle recall by (mitigation, ef, sync, kind, index size)."""
    pts = {}
    for _, r in df[df["mode"] == "idle"].iterrows():
        pq = pd.read_csv(Path(r["dir"]) / "per_query.csv")
        pq = pq[~pq["error"].astype(bool)]
        for kind, g in pq.groupby("kind"):
            pts.setdefault((r.mitigation, r.ef, r.sync, kind), {}).setdefault(r.n_write, []).append(g["recall_ack"].mean())
    return {k: sorted((n, float(np.mean(v))) for n, v in d.items()) for k, d in pts.items()}


def matched_idle(curve, mit, ef, sync, kind, n):
    # write_lock and paced are no-ops without writers, so its idle baseline is the plain one
    base = "none" if mit in ("write_lock", "paced") else mit
    pts = curve.get((base, ef, sync, kind)) or curve.get((base, ef, sync, "uniform"))
    if not pts:
        return np.nan
    xs, ys = zip(*pts)
    return float(np.interp(n, xs, ys))


def natural_rows(df, curve):
    out = []
    # natural workload only: real writes + mixed queries (excludes the real-pipeline e2e runs, analysed by crd.e2e_report)
    for _, r in df[(df["mode"] == "concurrent") & (df["writes"] == "real") & (df["targets"] == "mixed")].iterrows():
        pq = pd.read_csv(Path(r["dir"]) / "per_query.csv")
        pq = pq[~pq["error"].astype(bool) & (pq["phase"] == "B")]
        if pq.empty:
            continue
        base = np.array([matched_idle(curve, r.mitigation, r.ef, r.sync, k, n)
                         for k, n in zip(pq["kind"], pq["n_acked"])])
        crd_total = base - pq["recall_ack"].to_numpy()
        lag = (pq["recall_vis"] - pq["recall_ack"]).to_numpy()
        out.append({**{c: r[c] for c in ("run", "mitigation", "rate", "batch", "ef", "sync", "seed", "pace")},
                    "freshness_ms": r.get("freshness_ms_mean"), "freshness_p95": r.get("freshness_ms_p95"),
                    "idle_matched": np.nanmean(base), "recall_ack": pq["recall_ack"].mean(),
                    "recall_vis": pq["recall_vis"].mean(), "crd_total": np.nanmean(crd_total),
                    "crd_lag": lag.mean(), "crd_inconsistency": np.nanmean(base - pq["recall_vis"].to_numpy()),
                    "recent_recall": pq.loc[pq.kind == "recent", "recall_ack"].mean(),
                    "recent_idle": np.nanmean([matched_idle(curve, r.mitigation, r.ef, r.sync, "recent", n)
                                               for n in pq.loc[pq.kind == "recent", "n_acked"]]),
                    "lat_p50": pq["latency_ms"].median(), "lat_p95": pq["latency_ms"].quantile(.95),
                    "write_tput": r.get("write_throughput_vps"), "write_wait_p95": r.get("write_wait_ms_p95"),
                    "staleness_s": r.get("staleness_s"), "recall_scope": r.get("recall_scope"),
                    "lag_miss": pq["lag_miss"].mean(), "mixed_state": pq["mixed_state"].mean(),
                    "ann_miss": pq["ann_miss"].mean(), "unacked_returned": pq["unacked_returned"].mean(),
                    "pairs_differ": r.get("pairs_differ_no_concurrent_ack"), "n_queries": len(pq)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_crd")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    df = collect(a.runs)
    df.to_csv(out / "all_runs.csv", index=False)

    aba = df[(df.writes == "decoy") & (df["mode"] == "concurrent") & ~df.run.str.startswith(("locust_", "hnswlib"))]
    if len(aba):
        t = agg(aba, ["embedded", "scale_n", "rate", "batch", "ef", "sync"], ["recall_A", "recall_B", "recall_C", "degradation_AB_paired",
                "lat_p95_A", "lat_p95_B", "write_throughput_vps", "visibility_lag_ms_p50", "audit_missing"])
        t.to_csv(out / "aba.csv", index=False)
        print("\n=== ABA (pure degradation, fixed ground truth) ===")
        print(t[["embedded", "scale_n", "rate", "batch", "ef", "sync", "n_seeds", "recall_A", "recall_B", "degradation_AB_paired",
                 "degradation_AB_paired_ci", "lat_p95_A", "lat_p95_B", "write_throughput_vps"]].round(4).to_string(index=False))

    vis = df[(df.writes == "real") & (df["mode"] == "concurrent") & (df.targets == "mixed") & (df.run.str.startswith("vis_"))]
    if len(vis):
        t = agg(vis, ["rate", "batch", "qps"], ["visibility_lag_ms_p50", "visibility_lag_ms_p95", "visibility_lag_ms_max",
                "batches_never_visible", "batches_unprobeable", "write_throughput_vps", "audit_missing"])
        t.to_csv(out / "vis.csv", index=False)
        print("\n=== Visibility lag (indexing delay) ===")
        print(t[["rate", "batch", "qps", "n_seeds", "visibility_lag_ms_p50", "visibility_lag_ms_p95",
                 "visibility_lag_ms_max", "batches_never_visible", "write_throughput_vps", "audit_missing"]].round(2).to_string(index=False))

    con = df[df.run.str.startswith("con_")]
    if len(con):
        t = agg(con, ["rate", "batch"], ["flickers", "watch_polls", "query_minus_get_ms_p50_query_first", "query_minus_get_ms_p50_get_first",
                "query_minus_get_ms_debiased", "query_minus_get_ms_abs_p95", "visibility_lag_ms_p50", "audit_missing"])
        t.to_csv(out / "consistency.csv", index=False)
        print("\n=== Consistency (flicker = visible then not visible; get vs query visibility) ===")
        print(t.round(3).to_string(index=False))

    curve = idle_curve(df)
    nat = natural_rows(df[~df.run.str.startswith(("vis_", "con_", "qa_"))], curve)  # qa_* = answer-evaluation runs
    if len(nat):
        nat.to_csv(out / "natural_per_run.csv", index=False)
        cols = ["idle_matched", "recall_ack", "recall_vis", "crd_total", "crd_lag", "crd_inconsistency", "recent_recall",
                "recent_idle", "lat_p50", "lat_p95", "write_tput", "write_wait_p95", "staleness_s", "recall_scope",
                "lag_miss", "mixed_state", "ann_miss", "unacked_returned", "n_queries", "freshness_ms", "freshness_p95"]
        t = agg(nat, ["mitigation", "pace", "rate", "batch"], cols)
        t.to_csv(out / "natural.csv", index=False)
        print("\n=== Natural workload: CRD = lag + inconsistency (matched idle baseline) ===")
        print(t[["mitigation", "pace", "rate", "batch", "n_seeds", "idle_matched", "recall_ack", "crd_total", "crd_total_ci",
                 "crd_lag", "crd_inconsistency", "lat_p95", "freshness_ms", "write_tput"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
