"""Resumable controlled-experiment suites (each run is scored right after it finishes).

  aba     pure degradation: decoy writes + fixed baseline queries, phases A(idle)/B(writes)/C(settled)
  vis     indexing delay: per-batch visibility lag with (qps>0) and without (qps=0) query load
  natural real writes + mixed queries, with idle baselines at matched index sizes
  mitig   none / write_lock / read_epoch in the natural workload
Usage: python -m crd.suite <suite> [--seeds 3]
"""
import argparse
import itertools
import os
import subprocess
import sys
from pathlib import Path

OUT = Path("runs_crd")


def spec(name, **kw):
    return {"name": name, **kw}


def aba_suite():
    out = []
    for rate, batch in itertools.product([500, 1000, 2000, 5000], [32, 128, 512]):
        out.append(dict(tag="aba", rate=rate, batch=batch, ef=50, sync=1000))
    for sync in (100, 10000):
        out.append(dict(tag="aba", rate=2000, batch=128, ef=50, sync=sync))
    for rate, batch in itertools.product([1000, 5000], [128, 512]):
        out.append(dict(tag="aba", rate=rate, batch=batch, ef=10, sync=1000))
    return out


def vis_suite():
    return [dict(tag="vis", rate=r, batch=b, qps=q, ef=50, sync=1000)
            for r, b, q in itertools.product([500, 2000, 5000], [32, 128, 512], [0, 60])]


NAT_SIZES = [0, 2000, 4000, 6000, 8000]


def natural_suite():
    out = [dict(tag="nat", rate=r, batch=b, ef=50, sync=1000) for r, b in itertools.product([500, 2000], [32, 512])]
    out += [dict(tag="idle", size=n, ef=50, sync=1000) for n in NAT_SIZES]
    return out


def mitig_suite():
    return [dict(tag="nat", rate=r, batch=b, mitigation=m, ef=50, sync=1000)
            for r, b, m in itertools.product([2000], [32, 512], ["none", "write_lock", "read_epoch"])] + \
           [dict(tag="idle", size=n, ef=50, sync=1000, mitigation=m) for m in ("read_epoch",) for n in NAT_SIZES]


def paced_suite():
    # same logical batches of 512 at 2000 vectors/s; paced splits each into sub-batches spread over its interval
    return [dict(tag="nat", rate=2000, batch=512, mitigation="none", ef=50, sync=1000),
            dict(tag="nat", rate=2000, batch=512, mitigation="paced", pace=32, ef=50, sync=1000),
            dict(tag="nat", rate=2000, batch=512, mitigation="paced", pace=64, ef=50, sync=1000),
            dict(tag="nat", rate=500, batch=512, mitigation="paced", pace=32, ef=50, sync=1000)]


def consist_suite():
    return [dict(tag="con", rate=r, batch=b, ef=50, sync=1000) for r, b in itertools.product([500, 2000], [32, 512])]


def scale_suite():
    # same ABA design on much larger (partly synthetic) indexes: where could degradation start to appear?
    return [dict(tag="aba", rate=r, batch=b, ef=50, sync=1000, scale=n) for n in (87000, 187000)
            for r, b in ((2000, 128), (5000, 512))]


def embedded_suite():
    return [dict(tag="aba", rate=r, batch=b, ef=50, sync=1000, embedded=True, scale=n)
            for n in (0, 87000) for r, b in ((2000, 128), (5000, 512))]


def contrast_suite():
    # raw hnswlib (no write buffering): same ABA design as Chroma; the lock variant tests the mitigation
    base = [dict(tag="hn", rate=r, batch=b) for r in (2000, 5000) for b in (128, 512)]
    return base + [dict(tag="hn", rate=5000, batch=512, lock=True), dict(tag="hn", rate=2000, batch=128, lock=True)]


SUITES = {"contrast": contrast_suite, "scale": scale_suite, "embedded": embedded_suite, "aba": aba_suite, "vis": vis_suite, "natural": natural_suite, "mitig": mitig_suite,
          "paced": paced_suite, "consist": consist_suite}


def build(c, seed):
    mit = c.get("mitigation", "none")
    if c["tag"] == "hn":
        name = f"hnswlib{'_lock' if c.get('lock') else ''}_r{c['rate']}_b{c['batch']}_seed{seed}"
        args = ["--rate", str(c["rate"]), "--batch", str(c["batch"]), "--n-write", "30000", "--qps", "120",
                "--seed", str(seed)] + (["--lock"] if c.get("lock") else [])
        return name, args
    if c["tag"] == "idle":
        name = f"idle_{mit}_n{c['size']}_ef{c['ef']}_s{c['sync']}_seed{seed}"
        args = ["--mode", "idle", "--n-write", str(c["size"]), "--idle-seconds", "10", "--qps", "50",
                "--mitigation", mit]
    elif c["tag"] == "aba":
        tag = ("emb" if c.get("embedded") else "") + (f"_n{c['scale']}" if c.get("scale") else "")
        name = f"aba{tag}_r{c['rate']}_b{c['batch']}_ef{c['ef']}_s{c['sync']}_seed{seed}"
        args = ["--writes", "decoy", "--targets", "baseline", "--n-write", "12000", "--qps", "60",
                "--pre-s", "8", "--post-s", "8"]
        if c.get("scale"):
            args += ["--scale-n", str(c["scale"])]
        if c.get("embedded"):
            args += ["--embedded"]
    elif c["tag"] == "vis":
        name = f"vis_r{c['rate']}_b{c['batch']}_q{c['qps']}_seed{seed}"
        args = ["--n-write", "4000", "--qps", str(c["qps"]), "--post-s", "3"]
    elif c["tag"] == "con":
        name = f"con_r{c['rate']}_b{c['batch']}_seed{seed}"
        args = ["--n-write", "4000", "--qps", "60", "--consistency", "--post-s", "3"]
    else:
        pace = f"_p{c['pace']}" if c.get("pace") else ""
        name = f"nat_{mit}{pace}_r{c['rate']}_b{c['batch']}_ef{c['ef']}_s{c['sync']}_seed{seed}"
        args = ["--n-write", "8000", "--qps", "50", "--mitigation", mit, "--post-s", "3"]
        if c.get("pace"):
            args += ["--pace-size", str(c["pace"])]
    args += ["--ef-search", str(c["ef"]), "--sync-threshold", str(c["sync"]), "--seed", str(seed)]
    if c["tag"] != "idle":
        args += ["--rate", str(c["rate"]), "--batch", str(c["batch"])]
    return name, args


def restart_chroma_if_needed(limit_gib=4.0):
    """Chroma keeps deleted collections' indexes in memory; restart before it nears the container limit."""
    import subprocess
    import time as _t
    out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "ragtear-chroma-1"],
                         capture_output=True, text=True).stdout.split("/")[0].strip()
    try:
        val = float(out.rstrip("GiBMiB")) / (1 if out.endswith("GiB") else 1024)
    except ValueError:
        return
    if val > limit_gib:
        subprocess.run(["docker", "restart", "ragtear-chroma-1"], capture_output=True)
        import urllib.request
        for _ in range(60):
            try:
                urllib.request.urlopen("http://localhost:8001/api/v2/heartbeat", timeout=2)
                return
            except Exception:
                _t.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    from crd.score import score_run
    for c in SUITES[a.suite]():
        for seed in range(a.seeds):
            name, args = build(c, seed)
            if (OUT / name / "score.json").exists():
                continue
            if c["tag"] != "hn":
                restart_chroma_if_needed()
            module = "crd.contrast" if c["tag"] == "hn" else "crd.harness"
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", module, "--name", name,
                                "--out", str(OUT), *args], env={**os.environ, "PYTHONPATH": "."},
                               capture_output=True, text=True)
            if r.returncode:
                print("FAILED", name, r.stderr[-400:], flush=True)
                continue
            score_run(OUT / name)
            print(r.stdout.strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
