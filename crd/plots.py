"""Figures for the report, built from results/*.csv (run crd.analyze first).  python -m crd.plots"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R, F = Path("results"), Path("results/figures")
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
C = {32: "#2a7ab9", 128: "#e08a1e", 512: "#b5403a"}


def ticks(ax, values, axis="x"):
    """Explicit, non-overlapping log-axis ticks."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    fmt = FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(values))
    a.set_major_formatter(fmt)
    a.set_minor_locator(NullLocator())


def aba():
    p = R / "aba.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[(d.ef == 50) & (d.sync == 1000) & (~d.embedded.astype(bool)) & (d.scale_n == 0)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for b, g in d.groupby("batch"):
        g = g.sort_values("rate")
        ax[0].errorbar(g.rate, g.degradation_AB_paired * 100, yerr=g.degradation_AB_paired_ci * 100, marker="o",
                       color=C[b], label=f"batch {b}", capsize=3)
        ax[1].plot(g.rate, g.lat_p95_B, marker="o", color=C[b], label=f"batch {b}")
    ax[0].axhline(0, color="#888", lw=.8)
    ax[0].set(xscale="log", xlabel="target write rate (vectors/s)", ylabel="recall loss, A - B (points)",
              title="Retrieval degradation (fixed ground truth)")
    ax[1].axhline(d.lat_p95_A.mean(), color="#888", ls="--", lw=.8)
    ax[1].text(d.rate.min(), d.lat_p95_A.mean() + 2, "idle p95", color="#666", fontsize=8)
    ax[1].set(xscale="log", xlabel="target write rate (vectors/s)", ylabel="query p95 latency during writes (ms)",
              title="Query latency cost")
    ax[1].legend(frameon=False)
    for a in ax:
        ticks(a, [500, 1000, 2000, 5000])
    fig.tight_layout()
    fig.savefig(F / "fig1_degradation_vs_latency.png")


def scale():
    p = R / "aba.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[(d.ef == 50) & (d.sync == 1000) & (((d.rate == 2000) & (d.batch == 128)) | ((d.rate == 5000) & (d.batch == 512)))]
    d["size"] = 12866 + d.scale_n
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for (emb, rate), g in d.groupby([d.embedded.astype(bool), "rate"]):
        g = g.sort_values("size")
        lab = f"{'embedded' if emb else 'server'}, {int(rate)}/s"
        ls = "--" if emb else "-"
        ax[0].errorbar(g["size"], g.degradation_AB_paired * 100, yerr=g.degradation_AB_paired_ci * 100, marker="o", ls=ls, label=lab, capsize=3)
        ax[1].plot(g["size"], g.recall_A, marker="o", ls=ls, label=lab)
        ax[2].plot(g["size"], g.lat_p95_B, marker="o", ls=ls, label=lab)
    ax[0].axhline(0, color="#888", lw=.8)
    ax[0].set(xscale="log", xlabel="index size (vectors, partly synthetic above 13k)", ylabel="recall loss, A - B (points)",
              title="Degradation vs scale")
    ax[1].set(xscale="log", xlabel="index size", ylabel="idle recall@10", title="Baseline ANN recall (no writes)")
    ax[2].set(xscale="log", yscale="log", xlabel="index size", ylabel="query p95 during writes (ms)", title="Latency cost vs scale")
    ax[2].legend(frameon=False, fontsize=7)
    for a in ax:
        ticks(a, [13000, 100000, 200000])
    fig.tight_layout()
    fig.savefig(F / "fig5_scale_embedded.png")


def e2e():
    p = R / "e2e_report.csv"
    if not p.exists():
        return
    d = pd.read_csv(p, index_col=0)
    keys = [("lat_p95_A_before", "before streaming"), ("lat_p95_outside_write_in_B", "streaming, between bursts"),
            ("lat_p95_in_write", "during a Spark write burst"), ("lat_p95_C_after", "after drain")]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = .38
    for i, run in enumerate(d.columns):
        ax.bar([j + (i - .5) * w for j in range(len(keys))], [float(d.loc[k, run]) for k, _ in keys], w, label=run)
    ax.set_xticks(range(len(keys)), [n for _, n in keys], fontsize=8)
    ax.set(yscale="log", ylabel="query p95 latency (ms)", title="Real Kafka -> Spark -> Chroma pipeline")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(F / "fig6_real_pipeline.png")


def contrast():
    p = R / "contrast_per_run.csv"
    if not p.exists():
        return
    import json
    d = pd.read_csv(p)
    u = d[~d.lock.astype(bool)]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ph = ["A", "B", "C"]
    ax[0].plot(ph, [u[f"static_{x}"].mean() for x in ph], marker="o", color="#888", label="static rebuild (no concurrency)")
    ax[0].plot(ph, [u[f"concurrent_{x}"].mean() for x in ph], marker="o", color="#b5403a", label="concurrent run")
    ax[0].set(ylabel="recall@10", title="hnswlib: drift is index content, not concurrency",
              xticks=[0, 1, 2], xticklabels=["A: before writes", "B: writing", "C: after"])
    ax[0].legend(frameon=False, fontsize=8)
    eff = [(f"{'lock' if l else 'no lock'}", g["effect_B"]) for l, g in d.groupby(d.lock.astype(bool))]
    from scipy import stats
    for i, (lab, x) in enumerate(eff):
        h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
        ax[1].errorbar([i], [x.mean() * 100], yerr=[h * 100], marker="o", capsize=4, color="#2a7ab9")
    ax[1].axhline(0, color="#888", lw=.8)
    ax[1].set(xticks=[0, 1], xticklabels=[e[0] for e in eff], xlim=(-.6, 1.6), ylabel="recall loss vs matched static (points)",
              title="Concurrency effect (95% CI)")
    rows = []
    for name in ("hnswlib_r2000_b128", "hnswlib_lock_r2000_b128", "hnswlib_r5000_b512", "hnswlib_lock_r5000_b512"):
        vals = [json.loads((Path("runs_crd") / f"{name}_seed{s}" / "score.json").read_text())["lat_p95_B"] for s in range(3)
                if (Path("runs_crd") / f"{name}_seed{s}" / "score.json").exists()]
        if vals:
            rows.append((name.replace("hnswlib_", "").replace("_", " "), sum(vals) / len(vals)))
    ax[2].bar([r[0] for r in rows], [r[1] for r in rows], color=["#2a7ab9", "#b5403a"] * 2)
    ax[2].set(yscale="log", ylabel="query p95 during writes (ms)", title="Cost of write-locking")
    plt.setp(ax[2].get_xticklabels(), rotation=20, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "fig7_hnswlib_contrast.png")


def vis():
    p = R / "vis.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for (b, q), g in d.groupby(["batch", "qps"]):
        g = g.sort_values("rate")
        ax.plot(g.rate, g.visibility_lag_ms_p95, marker="o", color=C[b], ls="-" if q else "--",
                label=f"batch {b}, {'with' if q else 'no'} queries")
    ax.set(xscale="log", xlabel="target write rate (vectors/s)", ylabel="visibility lag p95 (ms)",
           title="Indexing delay: time from ack to searchable")
    ax.legend(frameon=False, fontsize=7)
    ticks(ax, [500, 2000, 5000])
    fig.tight_layout()
    fig.savefig(F / "fig2_visibility_lag.png")


def mitig():
    p = R / "natural.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[(d.rate == 2000)]
    d["label"] = d.mitigation + d.pace.fillna(0).apply(lambda x: f"({int(x)})" if x else "") + " b" + d.batch.astype(str)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
    ax[0].bar(d.label, d.recall_ack, yerr=d.recall_ack_ci, color="#2a7ab9", capsize=3)
    ax[0].set(ylim=(.95, 1), ylabel="recall@10 vs acknowledged data", title="Recall")
    ax[1].bar(d.label, d.lat_p95, color="#b5403a")
    ax[1].set(ylabel="query p95 latency (ms)", title="Query latency", yscale="log")
    ax[2].bar(d.label, d.write_tput, color="#3d8c5a")
    ax[2].set(ylabel="achieved write throughput (vectors/s)", title="Write throughput")
    for a in ax:
        a.tick_params(axis="x", labelsize=7)
        plt.setp(a.get_xticklabels(), rotation=40, ha="right")
    fig.tight_layout()
    fig.savefig(F / "fig3_mitigations.png")


def answers():
    p = R / "answer_summary.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = range(len(d))
    ax.bar([i - .2 for i in x], d.hit_at_k, .4, label="gold chunk in top-5", color="#2a7ab9")
    ax.bar([i + .2 for i in x], d.accuracy, .4, label="answer correct", color="#e08a1e")
    ax.set_xticks(list(x), d.condition.str.replace("qa_", ""), rotation=20, fontsize=8)
    ax.set(ylim=(0, 1), title="Answer-level quality by condition")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(F / "fig4_answer_quality.png")


if __name__ == "__main__":
    for f in (aba, vis, mitig, answers, scale, e2e, contrast):
        f()
    print("figures:", sorted(x.name for x in F.glob("*.png")))
