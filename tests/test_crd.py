"""Correctness tests for the CRD measurement code, using cases with known answers.

The scorer produces every number in the report, so it is tested against synthetic logs whose
correct recall / phase / classification can be computed by hand.
"""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from crd.data import decoys
from crd.rwlock import RWLock
from crd.score import Truth

ART = Path("artifacts")
HAVE_ART = (ART / "baseline_vectors.npy").exists() and (ART / "baseline_qvecs.npy").exists()


class TestTruth(unittest.TestCase):
    def test_plain_top_k(self):
        scores = np.array([.9, .8, .7, .6, .5])
        t = Truth(scores, np.arange(5), 2)
        self.assertEqual(t.set, {0, 1})
        self.assertEqual(t.hits({0, 1}), 2)
        self.assertEqual(t.hits({0, 4}), 1)

    def test_ties_count_as_hits(self):
        # rows 1 and 2 are exact twins: returning either is a correct top-2 answer
        scores = np.array([.9, .8, .8, .1])
        t = Truth(scores, np.arange(4), 2)
        self.assertEqual(t.hits({0, 1}), 2)
        self.assertEqual(t.hits({0, 2}), 2)
        self.assertEqual(t.hits({0, 3}), 1)

    def test_candidate_restriction(self):
        # a returned vector outside the candidate set (not yet acknowledged) is never a hit
        scores = np.array([.5, .4, .99])
        t = Truth(scores, np.array([0, 1]), 1)
        self.assertEqual(t.set, {0})
        self.assertEqual(t.hits({2}), 0)
        self.assertEqual(t.hits({0}), 1)

    def test_k_larger_than_candidates(self):
        t = Truth(np.array([.3, .2]), np.arange(2), 5)
        self.assertEqual(t.set, {0, 1})


class TestRWLock(unittest.TestCase):
    def test_readers_share(self):
        lock, inside, peak = RWLock(), [0], [0]
        guard = threading.Lock()

        def reader():
            with lock.read():
                with guard:
                    inside[0] += 1
                    peak[0] = max(peak[0], inside[0])
                time.sleep(0.05)
                with guard:
                    inside[0] -= 1
        ts = [threading.Thread(target=reader) for _ in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertGreater(peak[0], 1)

    def test_writer_excludes_readers(self):
        lock, events = RWLock(), []

        def writer():
            with lock.write():
                events.append("w_in")
                time.sleep(0.15)
                events.append("w_out")

        def reader():
            time.sleep(0.03)  # arrive while the writer holds the lock
            with lock.read():
                events.append("r_in")
        tw, tr = threading.Thread(target=writer), threading.Thread(target=reader)
        tw.start(); tr.start(); tw.join(); tr.join()
        self.assertEqual(events, ["w_in", "w_out", "r_in"])


class TestDecoys(unittest.TestCase):
    def test_deterministic_and_normalised(self):
        (i1, v1), (i2, v2) = decoys(50), decoys(50)
        self.assertEqual(i1, i2)
        np.testing.assert_array_equal(v1, v2)
        np.testing.assert_allclose(np.linalg.norm(v1, axis=1), 1.0, atol=1e-5)

    def test_prefix_stable(self):
        # scoring regenerates decoys with the run's n_write; a longer set must extend a shorter one
        np.testing.assert_array_equal(decoys(10)[1], decoys(30)[1][:10])


@unittest.skipUnless(HAVE_ART, "needs artifacts/ (run crd/precompute.py and crd/qvecs.py)")
class TestScorerKnownAnswers(unittest.TestCase):
    """Build a tiny run whose correct recall, phases and failure classes are known exactly."""

    @classmethod
    def setUpClass(cls):
        from crd.data import load_world
        cls.W = load_world(300, "decoy")
        cls.nb, cls.V, cls.Q = cls.W["nb"], cls.W["vecs"], cls.W["q"]
        cls.ids = cls.W["ids"]

    def exact(self, src, n_rows, k=10):
        s = self.V[:n_rows] @ self.Q[src]
        return [self.ids[i] for i in np.argsort(-s)[:k]]

    def make_run(self, queries, acks=None, probes=None):
        d = Path(tempfile.mkdtemp())
        cfg = {"mode": "concurrent", "mitigation": "none", "writes": "decoy", "k": 10, "n_write": 300,
               "n_baseline": self.nb, "pre_s": 1.0}
        (d / "config.json").write_text(json.dumps(cfg))
        acks = acks if acks is not None else [
            {"batch": 0, "i0": 0, "i1": 100, "epoch": 1, "t_due": 1.0, "t_issue": 1.0, "t_lock_acquired": 1.0, "t_ack": 1.1},
            {"batch": 1, "i0": 100, "i1": 300, "epoch": 2, "t_due": 1.2, "t_issue": 1.2, "t_lock_acquired": 1.2, "t_ack": 1.3}]
        probes = probes if probes is not None else [{"batch": 0, "t_ack": 1.1, "t_visible": 1.11},
                                                    {"batch": 1, "t_ack": 1.3, "t_visible": 1.31}]
        for name, rows in (("acks", acks), ("queries", queries), ("probes", probes)):
            (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return d

    def q(self, qid, src, t, ids):
        return {"qid": qid, "rep": 0, "src": src, "kind": "fixed", "t_issue": t, "t_start": t, "t_return": t + .005,
                "latency_ms": 5.0, "epoch": 0, "ids": ids, "error": None}

    def test_perfect_results_score_one_and_phases(self):
        from crd.score import score_run
        src = 5
        qs = [self.q("a", src, 0.5, self.exact(src, self.nb)),            # phase A: before writes
              self.q("b", src, 1.2, self.exact(src, self.nb + 100)),      # phase B: batch 0 acked, batch 1 not
              self.q("c", src, 5.0, self.exact(src, self.nb + 300))]      # phase C: everything acked and settled
        s = score_run(self.make_run(qs))
        self.assertAlmostEqual(s["recall_ack"], 1.0)
        self.assertEqual((s["n_A"], s["n_B"], s["n_C"]), (1, 1, 1))
        self.assertAlmostEqual(s["recall_A"], 1.0)
        self.assertAlmostEqual(s["degradation_AB_paired"], 0.0)

    def test_wrong_results_score_zero(self):
        from crd.score import score_run
        src = 7
        worst = [self.ids[i] for i in np.argsort(self.V[:self.nb] @ self.Q[src])[:10]]
        s = score_run(self.make_run([self.q("a", src, 0.5, worst)]))
        self.assertAlmostEqual(s["recall_ack"], 0.0)

    def test_ground_truth_depends_on_ack_time(self):
        """A planted decoy that IS the top-1 only counts once its batch has been acknowledged."""
        from crd.score import score_run
        src = 11
        planted = self.nb + 150  # lives in batch 1 (acked at t=1.3)
        self.V[planted] = self.Q[src]  # make it an exact match for the query
        try:
            before = self.exact(src, self.nb + 100)   # correct answer at t=1.2 (planted not yet acked)
            after = self.exact(src, self.nb + 300)    # correct answer at t=2.0 (planted acked)
            self.assertIn(self.ids[planted], after)
            self.assertNotIn(self.ids[planted], before)
            qs = [self.q("early", src, 1.2, before), self.q("late", src, 2.0, after)]
            import crd.score as sc
            real_loader = sc.load_vectors
            sc.load_vectors = lambda cfg: (self.V, self.ids, self.Q, self.nb)
            try:
                s = score_run(self.make_run(qs))
            finally:
                sc.load_vectors = real_loader
            self.assertAlmostEqual(s["recall_ack"], 1.0)
            # returning the planted vector EARLY (before its ack) is a dirty read, and not a correct hit
            dirty = [self.ids[planted]] + before[:9]
            sc.load_vectors = lambda cfg: (self.V, self.ids, self.Q, self.nb)
            try:
                s2 = score_run(self.make_run([self.q("dirty", src, 1.2, dirty)]))
            finally:
                sc.load_vectors = real_loader
            self.assertGreater(s2["unacked_returned"], 0)
            self.assertLess(s2["recall_ack"], 1.0)
        finally:
            self.V[planted] = decoys(300)[1][150]  # restore

    def test_lag_miss_classification(self):
        """A true top-k member from a batch that was acked but not yet searchable is a lag miss."""
        from crd.score import score_run
        src = 13
        planted = self.nb + 50  # batch 0
        self.V[planted] = self.Q[src]
        try:
            truth = self.exact(src, self.nb + 100)  # at t=1.2 batch 0 is acknowledged
            missing = [i for i in truth if i != self.ids[planted]] + [self.ids[0]]
            # probe says batch 0 only became visible at t=2.0 -> query at t=1.2 predates visibility
            probes = [{"batch": 0, "t_ack": 1.1, "t_visible": 2.0}, {"batch": 1, "t_ack": 1.3, "t_visible": 2.0}]
            import crd.score as sc
            real_loader = sc.load_vectors
            sc.load_vectors = lambda cfg: (self.V, self.ids, self.Q, self.nb)
            try:
                s = score_run(self.make_run([self.q("x", src, 1.2, missing[:10])], probes=probes))
            finally:
                sc.load_vectors = real_loader
            self.assertGreaterEqual(s["lag_miss"], 1.0)
        finally:
            self.V[planted] = decoys(300)[1][50]


if __name__ == "__main__":
    unittest.main()
