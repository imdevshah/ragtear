#!/usr/bin/env bash
# Reproduce every number and figure in the report.   usage: ./run_all.sh [--with-e2e] [--skip-llm]
#
# Needs: Docker (Chroma 1.5.9 server), Python 3.11+ venv with requirements-crd.txt, and (unless --skip-llm)
# a local Ollama with qwen3:8b. Approximate wall time on a laptop: ~6 h (suites ~4 h, LLM answers ~1 h,
# optional real-Spark end-to-end ~1 h). Every step is resumable: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
E2E=0; LLM=1
for a in "$@"; do [ "$a" = "--with-e2e" ] && E2E=1; [ "$a" = "--skip-llm" ] && LLM=0; done

[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements-crd.txt
PY=".venv/bin/python -W ignore"; export PYTHONPATH=.

docker compose up -d --wait chroma

# 1. fixed inputs: embed the Task 1 splits with the pinned model, query vectors, exact-twin map
[ -f artifacts/baseline_vectors.npy ] || $PY crd/precompute.py
[ -f artifacts/baseline_qvecs.npy ]   || $PY crd/qvecs.py
[ -f artifacts/twin_count.npy ]       || $PY crd/twins.py

# 2. correctness tests (scorer against known answers)
$PY -m unittest tests.test_crd

# 3. controlled experiments (3 seeds each; resumable)
for s in aba vis natural mitig paced consist embedded scale contrast; do $PY -m crd.suite $s; done
for s in 0 1 2; do
  [ -f runs_crd/locust_r2000_b128_seed$s/score.json ] || \
    $PY -m crd.locust_run --name locust_r2000_b128_seed$s --rate 2000 --batch 128 --seed $s
done

# 4. answer-level evaluation (needs Ollama)
if [ "$LLM" = 1 ]; then
  [ -f artifacts/qa_set.json ] || $PY -m crd.answer_eval prep --n 250 --model qwen3:8b
  $PY -m crd.answer_eval retrieve --seeds 3
  $PY -m crd.answer_eval answer --model qwen3:8b
fi

# 5. real Kafka -> Spark -> Chroma end-to-end (optional, slow: Spark embeds ~33 vectors/s in Docker)
if [ "$E2E" = 1 ]; then
  docker compose build stream-job
  for r in e2e-01 e2e-02; do
    [ -f runs_crd/$r/score.json ] || $PY -m crd.e2e --run-id $r --rate 20 --limit $([ $r = e2e-01 ] && echo 600 || echo 2000) --qps 40
  done
  $PY -m crd.e2e_report e2e-01 e2e-02
fi

# 6. tables, figures, and a compact per-run export (raw logs stay local)
$PY -m crd.analyze
$PY -m crd.plots
mkdir -p results/run_scores
for d in runs_crd/*/; do
  n=$(basename "$d"); [ -f "$d/score.json" ] || continue
  mkdir -p "results/run_scores/$n"; cp "$d/score.json" "$d/config.json" "results/run_scores/$n/"
done
[ -f artifacts/answer_cache.json ] && cp artifacts/answer_cache.json results/answer_cache.json
$PY - <<'PYEOF'
import importlib.metadata as m, json, platform
pk = ["chromadb", "hnswlib", "sentence-transformers", "transformers", "torch", "numpy", "pandas", "scipy", "matplotlib", "locust", "httpx"]
json.dump({"python": platform.python_version(), "platform": platform.platform(),
           "packages": {p: m.version(p) for p in pk}}, open("results/environment.json", "w"), indent=2)
PYEOF
echo "done: results/ (tables, figures, run_scores, environment.json)"
