"""Embed the fixed Task 1 splits once so experiments control write rate exactly.

Uses the same chunker, model revision and normalization as the Spark pipeline,
so IDs ({page_id}-{rev_id}-{chunk}) and vectors match what stream_job.py writes.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import chunk_text, load_embedder, read_records  # noqa: E402

SPLIT = Path("data/task1-5000-split")
OUT = Path("artifacts")


def main():
    OUT.mkdir(exist_ok=True)
    embedder = load_embedder()
    tok = embedder.tokenizer
    for name in ("baseline", "incremental"):
        ids, docs, meta = [], [], []
        for order, rec in enumerate(read_records(SPLIT / f"{name}.jsonl")):
            for i, doc in enumerate(chunk_text(rec["text"], tokenizer=tok)):
                cid = f"{rec['page_id']}-{rec['rev_id']}-{i}"
                ids.append(cid)
                docs.append(doc)
                meta.append({"page_id": rec["page_id"], "rev_id": rec["rev_id"],
                             "title": rec["title"], "chunk": i, "record_order": order,
                             "edit_ts": rec["edit_ts"]})
        # De-duplicate identical chunk IDs (same revision seen twice).
        seen = {}
        for k, cid in enumerate(ids):
            seen.setdefault(cid, k)
        keep = sorted(seen.values())
        ids, docs, meta = [ids[k] for k in keep], [docs[k] for k in keep], [meta[k] for k in keep]
        vecs = embedder.encode(docs, batch_size=64, normalize_embeddings=True,
                               show_progress_bar=False).astype("float32")
        np.save(OUT / f"{name}_vectors.npy", vecs)
        (OUT / f"{name}_meta.json").write_text(json.dumps(
            {"ids": ids, "docs": docs, "meta": meta}), encoding="utf-8")
        print(f"{name}: {len(ids)} vectors", flush=True)


if __name__ == "__main__":
    main()
