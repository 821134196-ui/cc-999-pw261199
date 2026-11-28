"""Tests for the multi-partition Top-K executor."""

from __future__ import annotations

import random
import unittest

from multik.executor import (
    ExecutorError,
    Partition,
    Response,
    Scored,
    TopKExecutor,
    order_rank,
)


def rec(score, secondary, key):
    return Scored(score=score, secondary=secondary, key=key)


def execute_naive(records, k):
    return sorted(records, key=order_rank)[:k]


class ScriptedPartition:
    """Reply script, consumed one entry per call; the last entry repeats.

    Entries are either :class:`Response` or an exception to raise.  Every item
    served is recorded so tests can assert on duplicate deliveries.
    """

    def __init__(self, partition_id, script):
        self.partition_id = partition_id
        self._script = list(script)
        self.calls = 0
        self.served = []

    def fetch(self, _attempt):
        entry = self._script[min(self.calls, len(self._script) - 1)]
        self.calls += 1
        if isinstance(entry, Exception):
            raise entry
        self.served.extend(entry.items)
        return entry

    def as_partition(self):
        return Partition(self.partition_id, self.fetch)


def data_partition(partition_id, records, k):
    """A well-behaved partition: yields its own top-k, then exhausts."""
    state = {"done": False}

    def fetch(_attempt):
        if state["done"]:
            return Response(exhausted=True)
        state["done"] = True
        own = sorted(records, key=order_rank)[:k]
        return Response(tuple(own))

    return Partition(partition_id, fetch)


class TieBreakPruningTest(unittest.TestCase):
    """A partition hiding a same-score record that wins the stable tie-break."""

    @staticmethod
    def fill_top_three():
        # p1: a("aaa"), b("aab"); p2: c("aac"), d(90).
        # k-th place is c at score 100 / secondary "aac".
        p1 = data_partition("p1", [rec(100, "aaa", "a"), rec(100, "aab", "b")], 3)
        p2 = data_partition("p2", [rec(100, "aac", "c"), rec(90, "zzz", "d")], 3)
        return p1, p2

    def test_equal_score_candidate_still_displaces_kth(self):
        p1, p2 = self.fill_top_three()
        # x has the same score as the k-th place but an earlier secondary, so
        # it belongs ahead of c.  It is hidden in the partition's *remainder*:
        # the first reply yields nothing and only reports bound == k-th score.
        # Score-only pruning (bound <= kth) would stop here and miss x; the
        # executor must pull again and merge it.
        late = ScriptedPartition(
            "late",
            [
                Response((), upper_bound=100),
                Response((rec(100, "aab0", "x"), rec(10, "zzz", "y")),
                         exhausted=True),
            ],
        )

        executor = TopKExecutor(k=3)
        out = executor.run([p1, p2, late.as_partition()])

        self.assertEqual([r.key for r in out], ["a", "b", "x"])
        self.assertNotIn("c", [r.key for r in out])
        self.assertEqual(late.calls, 2)  # re-pulled because the bound tied
        self.assertFalse(executor.is_pruned("late"))
        self.assertTrue(executor.is_exhausted("late"))
        self.assertTrue(executor.is_complete())

    def test_equal_score_late_partition_after_round_one(self):
        # Same fact, but the revealing partition arrives only after the heap is
        # already full -- the classic late-arrival ordering.
        executor = TopKExecutor(k=3)
        p1, p2 = self.fill_top_three()
        executor.step(p1)
        executor.step(p2)
        self.assertEqual(executor.kth_score(), 100)

        late = ScriptedPartition(
            "late", [Response((rec(100, "aab0", "x"),), upper_bound=100)]
        )
        executor.step(late.as_partition())
        self.assertEqual([r.key for r in executor.results()], ["a", "b", "x"])
        self.assertFalse(executor.is_pruned("late"))

    def test_strictly_lower_bound_is_pruned_and_not_retried(self):
        p1, p2 = self.fill_top_three()
        executor = TopKExecutor(k=3)
        executor.step(p1)
        executor.step(p2)
        self.assertEqual(executor.kth_score(), 100)

        # Bound 99 is strictly below the k-th score: nothing it may still hold
        # can enter the top 3, even accounting for tie-breaks.
        late = ScriptedPartition("late", [Response((), upper_bound=99)])
        executor.step(late.as_partition())
        self.assertTrue(executor.is_pruned("late"))
        self.assertEqual(late.calls, 1)

        # A rerun must not pull it again, and the answer is unchanged.
        again = ScriptedPartition("late", [Response((), upper_bound=99)])
        out = executor.run([again.as_partition()])
        self.assertEqual(again.calls, 0)
        self.assertEqual([r.key for r in out], ["a", "b", "c"])

    def test_pruning_uses_threshold_after_merging_in_same_round(self):
        # p1 lifts the k-th score to 100.  p2's bound (99) is only known once
        # it replies, so it is called once; that single reply is enough to
        # prune it, and a rerun never touches it again.
        p1 = data_partition(
            "p1", [rec(100, "a", "a"), rec(100, "b", "b"), rec(100, "c", "c")], 3
        )
        p2 = ScriptedPartition("p2", [Response((), upper_bound=99)])
        executor = TopKExecutor(k=3)
        out = executor.run([p1, p2.as_partition()])
        self.assertEqual([r.key for r in out], ["a", "b", "c"])
        self.assertEqual(p2.calls, 1)
        self.assertTrue(executor.is_pruned("p2"))

        again = ScriptedPartition("p2", [Response((), upper_bound=99)])
        executor.run([again.as_partition()])
        self.assertEqual(again.calls, 0)

    def test_low_threshold_keeps_early_partition_live(self):
        # p2 is visited before the heap is full, so its bound of 99 cannot be
        # judged yet (kth_score is None).  It must not be pruned on the spot,
        # and it is only finished when it exhausts.
        p1 = data_partition("p1", [rec(100, "a", "a")], 3)
        p2 = ScriptedPartition(
            "p2",
            [Response((), upper_bound=99), Response((), upper_bound=99, exhausted=True)],
        )
        executor = TopKExecutor(k=3)
        executor.run([p1, p2.as_partition()])
        self.assertEqual(p2.calls, 2)
        self.assertFalse(executor.is_pruned("p2"))
        self.assertTrue(executor.is_exhausted("p2"))

    def test_bound_slightly_above_kth_forces_another_call(self):
        p1, p2 = self.fill_top_three()
        executor = TopKExecutor(k=3)
        executor.step(p1)
        executor.step(p2)

        late = ScriptedPartition(
            "late",
            [
                Response((), upper_bound=101),
                Response((), upper_bound=101, exhausted=True),
            ],
        )
        executor.run([late.as_partition()])
        self.assertEqual(late.calls, 2)
        self.assertTrue(executor.is_exhausted("late"))


class OrderingAndEdgeTest(unittest.TestCase):
    def test_stable_tie_break_across_partitions(self):
        # Every record has score 5; only secondary (then key) decides.  Shuffle
        # them across partitions so merge order cannot leak into the result.
        records = [
            rec(5, "d", "k4"), rec(5, "b", "k2"), rec(5, "a", "k1"),
            rec(5, "e", "k5"), rec(5, "c", "k3"), rec(5, "a", "k0"),
        ]
        shuffled = [
            records[3:5],
            records[0:3],
            records[5:] + records[3:4],
        ]
        parts = [data_partition(f"p{i}", rs, 3) for i, rs in enumerate(shuffled)]
        out = TopKExecutor(k=4).run(parts)
        self.assertEqual(
            [(r.secondary, r.key) for r in out],
            [("a", "k0"), ("a", "k1"), ("b", "k2"), ("c", "k3")],
        )

    def test_can_prune_is_strict(self):
        executor = TopKExecutor(k=2)
        executor.run([data_partition("p", [rec(100, "a", "a"), rec(90, "b", "b")], 2)])
        self.assertEqual(executor.kth_score(), 90)
        self.assertFalse(executor.can_prune(90))   # equality: must fetch
        self.assertTrue(executor.can_prune(89))    # strictly below: prune
        self.assertFalse(executor.can_prune(91))

    def test_under_filled_never_prunes(self):
        executor = TopKExecutor(k=5)
        executor.step(data_partition("p1", [rec(1, "a", "a")], 5))
        self.assertIsNone(executor.kth_score())
        self.assertFalse(executor.can_prune(-10 ** 9))

    def test_scores_may_be_strings(self):
        # Comparable non-numeric scores (e.g. ISO-8601 timestamps) work.
        executor = TopKExecutor(k=2)
        out = executor.run(
            [
                data_partition("p1", [rec("2026-11-10", "a", "a")], 2),
                data_partition(
                    "p2",
                    [rec("2026-11-28", "b", "b"), rec("2026-11-01", "c", "c")],
                    2,
                ),
            ]
        )
        self.assertEqual([r.key for r in out], ["b", "a"])

    def test_empty_partition_and_k_zero(self):
        with self.assertRaises(ValueError):
            TopKExecutor(k=0)
        self.assertEqual(
            TopKExecutor(k=3).run([data_partition("empty", [], 3)]), []
        )


class RetryTest(unittest.TestCase):
    """Transient failures, including a candidate whose acknowledgement was lost."""

    def test_lost_ack_retry_is_idempotent(self):
        # p2 hands over its candidates, then the call that would acknowledge
        # them raises.  The retry re-delivers the same candidates; the final
        # list must equal the clean run.
        items = (rec(50, "b", "r2"), rec(40, "c", "r3"))
        flaky = ScriptedPartition(
            "p2",
            [
                Response(items, upper_bound=50),        # candidates, ack lost
                TimeoutError("ack lost"),               # retry fails too
                Response(items, upper_bound=10, exhausted=True),
            ],
        )
        clean_p2 = data_partition("p2", list(items), 2)

        def run(partition):
            p1 = data_partition("p1", [rec(60, "a", "r1"), rec(30, "d", "r4")], 2)
            return TopKExecutor(k=2).run([p1, partition])

        clean = run(clean_p2)
        flaky_out = run(flaky.as_partition())

        self.assertEqual([r.key for r in clean], ["r1", "r2"])
        self.assertEqual([r.key for r in flaky_out], ["r1", "r2"])
        self.assertEqual(flaky.calls, 3)
        self.assertEqual(len(flaky.served), 4)  # r2/r3 delivered twice

    def test_duplicate_across_partitions_merges(self):
        # Replicated key served by two partitions; it appears once.
        p1 = data_partition("p1", [rec(10, "a", "dup"), rec(5, "b", "z")], 2)
        p2 = data_partition("p2", [rec(10, "a", "dup"), rec(9, "c", "y")], 2)
        out = TopKExecutor(k=2).run([p1, p2])
        self.assertEqual([r.key for r in out], ["dup", "y"])

    def test_lost_reply_after_delivery_is_idempotent(self):
        # The partition did stage and send its top-k, but the reply was lost,
        # so the client never saw it.  The retry must replay exactly those
        # records, and the merged answer must equal the clean run.
        records = [rec(70, "b", "s1"), rec(65, "c", "s2"), rec(20, "z", "s3")]
        staged = {"sent": False}

        def lossy(_attempt):
            if not staged["sent"]:
                staged["sent"] = True
                # server-side delivery happened; client-side it is lost
                raise TimeoutError("reply lost in flight")
            return Response(tuple(sorted(records, key=order_rank)[:2]), exhausted=True)

        p1 = data_partition("p1", [rec(80, "a", "t1"), rec(10, "y", "t2")], 2)
        got = TopKExecutor(k=2, max_retries=2).run(
            [p1, Partition("p2", lossy)]
        )
        clean = TopKExecutor(k=2).run(
            [
                data_partition("p1", [rec(80, "a", "t1"), rec(10, "y", "t2")], 2),
                data_partition("p2", records, 2),
            ]
        )
        self.assertEqual(got, clean)
        self.assertEqual([r.key for r in got], ["t1", "s1"])

    def test_retry_budget_exhausted_raises(self):
        def boom(_attempt):
            raise OSError("unreachable")

        executor = TopKExecutor(k=2, max_retries=2)
        with self.assertRaises(ExecutorError):
            executor.run([Partition("bad", boom)])
        self.assertEqual(executor.attempts["bad"], 3)

    def test_retry_recovers_then_completes(self):
        p1 = data_partition("p1", [rec(10, "a", "a"), rec(9, "b", "b")], 2)
        flaky = ScriptedPartition(
            "p2",
            [
                ConnectionError("down"),
                Response((rec(8, "c", "c"),), exhausted=True),
            ],
        )
        out = TopKExecutor(k=2).run([p1, flaky.as_partition()])
        self.assertEqual([r.key for r in out], ["a", "b"])
        self.assertEqual(flaky.calls, 2)


class SoundnessTest(unittest.TestCase):
    """Pruning and retries never change the answer versus a naive sort."""

    def test_random_fan_out_matches_naive(self):
        rng = random.Random(20261128)
        for trial in range(300):
            n_parts = rng.randint(1, 5)
            k = rng.randint(1, 6)
            specs = []
            for p in range(n_parts):
                recs = [
                    rec(rng.randint(0, 4), f"{rng.randint(0, 3):02d}", f"p{p}-{i}")
                    for i in range(rng.randint(0, 6))
                ]
                specs.append((f"p{p}", recs))

            naive = execute_naive([r for _, recs in specs for r in recs], k)

            # Staged partitions: a first response yields a random prefix as
            # candidates plus a genuine upper bound on the remainder, a second
            # yields the rest.  Attempts randomly fail, responses are repeated,
            # and a retry may re-deliver the same prefix.  Whether the executor
            # prunes after round one or pulls the remainder, the answer must
            # still equal the naive one.
            partitions = []
            for pid, recs in specs:
                cut = rng.randint(0, len(recs))
                head, tail = recs[:cut], recs[cut:]
                bound = max((r.score for r in tail), default=None)
                script = []
                if rng.random() < 0.4:
                    script.append(TimeoutError("lost"))
                script.append(Response(tuple(head), upper_bound=bound))
                if rng.random() < 0.4:
                    script.append(Response(tuple(head), upper_bound=bound))
                script.append(Response(tuple(tail), exhausted=True))
                partitions.append(ScriptedPartition(pid, script).as_partition())

            got = TopKExecutor(k=k, max_retries=2).run(partitions)
            self.assertEqual(got, naive, msg=f"trial={trial} k={k} specs={specs}")

    def test_pruned_implies_strictly_below_kth(self):
        rng = random.Random(7)
        for _ in range(200):
            k = rng.randint(1, 4)
            recs = [
                rec(rng.randint(0, 3), f"{rng.randint(0, 2)}", f"k{i}")
                for i in range(rng.randint(1, 8))
            ]
            bound = rng.randint(0, 3)
            p1 = data_partition("p1", recs, k)
            late = ScriptedPartition(
                "late",
                [Response((), upper_bound=bound),
                 Response((), upper_bound=bound, exhausted=True)],
            )
            executor = TopKExecutor(k=k)
            executor.run([p1, late.as_partition()])
            if executor.is_pruned("late"):
                self.assertIsNotNone(executor.kth_score())
                self.assertLess(bound, executor.kth_score())


if __name__ == "__main__":
    unittest.main()
