"""Shared loading of precomputed vectors, plus deterministic synthetic decoy vectors.

Decoys are random unit vectors. They are written to stress the HNSW graph / buffer
exactly like real inserts, but they essentially never belong to the true top-k of a
real query, so the ground truth of baseline-targeted queries stays fixed. This lets the
ABA experiment measure retrieval degradation without any visibility-lag confound.
"""
import json
from pathlib import Path

import numpy as np

ART = Path("artifacts")
DECOY_SEED = 12345


def decoys(n, dim=384):
    rng = np.random.default_rng(DECOY_SEED)
    v = rng.standard_normal((n, dim)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return [f"decoy-{i}" for i in range(n)], v


SYN_SEED, SYN_COS = 777, 0.9


def synthetic(n, pool, dim=384):
    """n perturbed copies of random pool vectors (cosine ~SYN_COS to their source, so never exact twins).

    Used ONLY for the scale extension; clearly synthetic. Keeps realistic cluster structure while
    multiplying the index size.
    """
    rng = np.random.default_rng(SYN_SEED)
    src = rng.integers(0, len(pool), n)
    g = rng.standard_normal((n, dim)).astype("float32")
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    tan = float(np.sqrt(1 - SYN_COS ** 2) / SYN_COS)
    v = pool[src] + tan * g
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return [f"syn-{i}" for i in range(n)], v.astype("float32")


def load_world(n_write, writes="real", scale_n=0):
    """Return ids, vectors, query vectors for baseline (+scale_n synthetic) + n_write written vectors."""
    out = {}
    for name in ("baseline", "incremental"):
        meta = json.loads((ART / f"{name}_meta.json").read_text())
        out[name] = (meta["ids"], np.load(ART / f"{name}_vectors.npy"), np.load(ART / f"{name}_qvecs.npy"))
    bi, bv, bq = out["baseline"]
    if writes == "decoy":
        wi, wv = decoys(n_write)
        wq = np.zeros_like(wv)
    else:
        n_write = min(n_write, len(out["incremental"][0]))
        wi, wv, wq = (out["incremental"][0][:n_write], out["incremental"][1][:n_write],
                      out["incremental"][2][:n_write])
    nb_real = len(bi)
    if scale_n:
        si, sv = synthetic(scale_n, np.concatenate([bv, out["incremental"][1]]))
        bi, bv, bq = bi + si, np.concatenate([bv, sv]), np.concatenate([bq, np.zeros_like(sv)])
    return {"nb": len(bi), "nb_real": nb_real, "ids": bi + wi, "vecs": np.concatenate([bv, wv]),
            "q": np.concatenate([bq, wq]), "w_ids": wi, "w_vecs": wv, "n_write": len(wi),
            "b_ids": bi, "b_vecs": bv}
