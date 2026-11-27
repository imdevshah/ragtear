"""One deterministic query vector per chunk: embedding of a ~25-word span of the chunk.

Queries built from a chunk's own text have that chunk as the natural gold answer,
so retrieval-level CRD can be measured at scale without an LLM. Answer-level
questions (Ollama) are generated separately by crd/answer_eval.py.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import load_embedder  # noqa: E402

ART = Path("artifacts")


def span(doc, rng, words=25):
    toks = doc.split()
    if len(toks) <= words:
        return doc
    start = rng.randrange(0, len(toks) - words + 1)
    return " ".join(toks[start:start + words])


def main():
    embedder = load_embedder()
    for name in ("baseline", "incremental"):
        docs = json.loads((ART / f"{name}_meta.json").read_text())["docs"]
        rng = random.Random(f"qvec-{name}")
        spans = [span(d, rng) for d in docs]
        vecs = embedder.encode(spans, batch_size=128, normalize_embeddings=True,
                               show_progress_bar=False).astype("float32")
        np.save(ART / f"{name}_qvecs.npy", vecs)
        (ART / f"{name}_spans.json").write_text(json.dumps(spans))
        print(name, vecs.shape, flush=True)


if __name__ == "__main__":
    main()
