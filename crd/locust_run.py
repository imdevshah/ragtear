"""Run one ABA-style experiment with Locust generating the queries.

  python -m crd.locust_run --name locust_r2000_b128 --rate 2000 --batch 128
Harness writes decoy vectors (writer only); Locust queries concurrently; the driver converts the
Locust log into the harness' queries.jsonl schema and scores it with crd.score.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--rate", type=float, default=2000)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--n-write", type=int, default=12000)
ap.add_argument("--pre-s", type=float, default=10)
ap.add_argument("--post-s", type=float, default=8)
ap.add_argument("--users", type=int, default=4)
ap.add_argument("--per-user-qps", type=float, default=15)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="runs_crd")
a = ap.parse_args()

run = Path(a.out) / a.name
run.mkdir(parents=True, exist_ok=True)
ready, lg = run / "ready.txt", run / "locust_raw.jsonl"
ready.unlink(missing_ok=True)
env = {**os.environ, "PYTHONPATH": ".", "LOCUST_COLLECTION": f"crd_{a.name}", "LOCUST_OUT": str(lg),
       "LOCUST_SEED": str(a.seed), "LOCUST_PER_USER_QPS": str(a.per_user_qps)}
h = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "crd.harness", "--name", a.name, "--out", a.out,
                      "--writes", "decoy", "--targets", "baseline", "--qps", "0", "--rate", str(a.rate),
                      "--batch", str(a.batch), "--n-write", str(a.n_write), "--pre-s", str(a.pre_s),
                      "--post-s", str(a.post_s), "--seed", str(a.seed), "--ready-file", str(ready)],
                     env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
while not ready.exists():
    if h.poll() is not None:
        sys.exit("harness exited early: " + h.stderr.read()[-500:])
    time.sleep(0.2)
t0_wall = float(ready.read_text())
duration = int(a.pre_s + a.n_write / a.rate * 1.6 + a.post_s)  # writes may be throughput-limited
loc = subprocess.run([sys.executable, "-W", "ignore", "-m", "locust", "-f", "crd/locustfile.py", "--headless",
                      "--users", str(a.users), "--spawn-rate", str(a.users), "-t", f"{duration}s",
                      "--only-summary", "--csv", str(run / "locust_stats")], env=env, capture_output=True, text=True)
h.wait()
(run / "locust_stdout.txt").write_text(loc.stdout + loc.stderr)
rows = [json.loads(l) for l in lg.read_text().splitlines()]
cfg = json.loads((run / "config.json").read_text())
with (run / "queries.jsonl").open("w") as f:
    for i, r in enumerate(sorted(rows, key=lambda r: r["t_issue_wall"])):
        t, tr = r["t_issue_wall"] - t0_wall, r["t_return_wall"] - t0_wall
        f.write(json.dumps({"qid": f"L-{i}", "rep": 0, "src": r["src"], "kind": "fixed", "t_issue": t, "t_start": t,
                            "t_return": tr, "latency_ms": (tr - t) * 1000, "epoch": 0, "ids": r["ids"],
                            "error": r["error"]}) + "\n")
from crd.score import score_run  # noqa: E402
s = score_run(run)
print(json.dumps({k: s.get(k) for k in ("n_queries", "n_errors", "recall_A", "recall_B", "recall_C",
                                        "degradation_AB_paired", "lat_p95_A", "lat_p95_B", "write_throughput_vps")}))
