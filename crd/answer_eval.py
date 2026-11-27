"""Answer-level evaluation: do concurrent writes cause wrong RAG answers?

  prep      generate questions from chunks of the INCREMENTAL split (written during the
            concurrent phase) with Ollama, embed them, map each to its gold chunk
  retrieve  run the harness with timed question queries under several conditions
  answer    feed each condition's retrieved chunks to the Ollama answer model and score
            correctness (cached by (question, retrieved ids): unchanged context reuses answer)

Failure attribution per question:
  retrieval_error  gold chunk not in top-k AND answer wrong      (the proposal's 3rd failure mode)
  generation_error gold chunk retrieved but answer still wrong   (LLM error, not index related)
Usage: python -m crd.answer_eval prep|retrieve|answer [--model qwen3:8b]
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from crd.suite import restart_chroma_if_needed

import requests

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")
ART, OUT = Path("artifacts"), Path("runs_crd")
QA = ART / "qa_set.json"

CONDITIONS = {  # name -> harness args
    "qa_idle": ["--mode", "idle", "--n-write", "19797", "--idle-seconds", "1", "--qps", "0"],
    "qa_idle_ef10": ["--mode", "idle", "--n-write", "19797", "--idle-seconds", "1", "--qps", "0", "--ef-search", "10"],
    "qa_none_r2000": ["--rate", "2000", "--batch", "128", "--n-write", "19797", "--qps", "50"],
    "qa_none_r5000_ef10": ["--rate", "5000", "--batch", "512", "--n-write", "19797", "--qps", "100",
                           "--workers", "8", "--ef-search", "10"],
    "qa_write_lock_r2000": ["--rate", "2000", "--batch", "128", "--n-write", "19797", "--qps", "50",
                            "--mitigation", "write_lock"],
    "qa_read_epoch_r2000": ["--rate", "2000", "--batch", "128", "--n-write", "19797", "--qps", "50",
                            "--mitigation", "read_epoch"],
}


def prep(a):
    ART.mkdir(exist_ok=True)
    qfile = ART / "questions.jsonl"
    if not qfile.exists():
        subprocess.run([sys.executable, "make_questions.py", "--edits", "data/task1-5000-split/incremental.jsonl",
                        "--out", str(qfile), "--n", str(a.n), "--model", a.model], check=True)
    meta = json.loads((ART / "incremental_meta.json").read_text())
    pos = {cid: i for i, cid in enumerate(meta["ids"])}
    items = [json.loads(l) for l in qfile.read_text().splitlines() if l.strip()]
    items = [it for it in items if it["gold_chunk_id"] in pos and pos[it["gold_chunk_id"]] < 19797]
    sys.path.insert(0, ".")
    from common import load_embedder
    vecs = load_embedder().encode([it["question"] for it in items], normalize_embeddings=True).tolist()
    for it, v in zip(items, vecs):
        it["gold_idx"], it["qvec"] = pos[it["gold_chunk_id"]], v
    QA.write_text(json.dumps(items))
    print(f"{len(items)} questions with gold chunks inside the written vectors")


def retrieve(a):
    for name, args in CONDITIONS.items():
        for seed in range(a.seeds):
            run = f"{name}_seed{seed}"
            if (OUT / run / "qa.jsonl").exists():
                continue
            restart_chroma_if_needed()
            extra = [] if "idle" in name else ["--post-s", "2", "--qa-delay-ms", str(a.delay_ms)]
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", "crd.harness", "--name", run, "--out", str(OUT),
                                "--qa", str(QA), "--seed", str(seed), *args, *extra],
                               env={**os.environ, "PYTHONPATH": "."}, capture_output=True, text=True)
            print(run, "ok" if not r.returncode else "FAILED " + r.stderr[-300:], flush=True)


def norm(t):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", t.lower())).strip()


def generate(model, question, contexts, cache, key):
    if key in cache:
        return cache[key]
    ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    prompt = ("Answer the question using ONLY the context. Reply with a short phrase. "
              "If the context does not contain the answer, reply exactly: NOT FOUND\n\n"
              f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:")
    r = requests.post(f"{OLLAMA}/api/generate", timeout=300, json={
        "model": model, "prompt": prompt, "stream": False, "think": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 60}})
    r.raise_for_status()
    cache[key] = r.json()["response"].strip()
    return cache[key]


def answer(a):
    items = {it["qid"]: it for it in json.loads(QA.read_text())}
    docs = {}
    for name in ("baseline", "incremental"):
        m = json.loads((ART / f"{name}_meta.json").read_text())
        docs.update(zip(m["ids"], m["docs"]))
    cache_path = ART / "answer_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    rows = []
    for d in sorted(OUT.glob("qa_*_seed*")):
        if not (d / "qa.jsonl").exists():
            continue
        cond = d.name.rsplit("_seed", 1)[0]
        for line in (d / "qa.jsonl").read_text().splitlines():
            r = json.loads(line)
            it = items[r["qid"]]
            ids = r["ids"]
            key = f"{a.model}|{r['qid']}|{'|'.join(ids)}"
            ans = generate(a.model, it["question"], [docs[i] for i in ids], cache, key)
            gold_in = it["gold_chunk_id"] in ids
            correct = norm(it["answer"]) in norm(ans)
            rows.append({"condition": cond, "run": d.name, "qid": r["qid"], "gold_in_topk": gold_in,
                         "correct": correct, "retrieval_error": (not gold_in) and not correct,
                         "generation_error": gold_in and not correct, "latency_ms": r["latency_ms"]})
            if len(rows) % 50 == 0:
                cache_path.write_text(json.dumps(cache))
    cache_path.write_text(json.dumps(cache))
    import pandas as pd
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/answer_per_question.csv", index=False)
    summ = df.groupby("condition").agg(n=("qid", "count"), hit_at_k=("gold_in_topk", "mean"),
                                       accuracy=("correct", "mean"), retrieval_error=("retrieval_error", "mean"),
                                       generation_error=("generation_error", "mean"),
                                       lat_ms=("latency_ms", "mean")).round(4)
    summ.to_csv("results/answer_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "retrieve", "answer"])
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--delay-ms", type=float, default=0.0)
    args = ap.parse_args()
    {"prep": prep, "retrieve": retrieve, "answer": answer}[args.stage](args)
