"""Count exact twins (cosine > 0.9999) for every vector in baseline + incremental.

Wikipedia revisions repeat chunks, so ~42% of vectors have an exact twin. The visibility probe only
uses twin-free vectors (otherwise a twin could be returned instead of the write being probed).
Writes artifacts/twin_count.npy.
"""
import numpy as np

b, i = np.load("artifacts/baseline_vectors.npy"), np.load("artifacts/incremental_vectors.npy")
V = np.concatenate([b, i])
cnt = np.zeros(len(V), int)
for s in range(0, len(V), 2000):
    S = V[s:s + 2000] @ V.T
    for r in range(S.shape[0]):
        S[r, s + r] = -1
    cnt[s:s + 2000] = (S > 0.9999).sum(1)
np.save("artifacts/twin_count.npy", cnt)
print(f"vectors with a twin: {(cnt > 0).mean():.3f}; with >=5 twins: {(cnt >= 5).mean():.3f}")
