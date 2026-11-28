# Multi-partition Top-K executor

`multik/executor.py` merges per-partition Top-K answers into one global Top-K.
It supports staged partition replies, sound pruning, and transparent retries
for replies that are lost or fail.

## Contract

A partition is a `Partition(partition_id, fetch)`; `fetch(attempt)` returns a
`Response`:

| field | meaning |
| --- | --- |
| `items` | records the partition claims are in **its** top-k |
| `upper_bound` | upper bound on the score of everything it has **not** yielded yet (`None` = no bound) |
| `exhausted` | nothing more will ever come from this partition |

Retries may repeat `items`; the executor keys on `Scored.key` and keeps exactly
one copy (the best-ranking occurrence).

Records are ordered by `(score desc, secondary asc, key asc)`. `key` is unique
and hashable, so the order is total: two records with the same score are still
strictly ordered.

## Pruning rule (the important bit)

```python
def can_prune(self, upper_bound):
    threshold = self.kth_score()
    return threshold is not None and upper_bound < threshold   # strict!
```

A partition may be dropped only when its bound is **strictly less** than the
current k-th score. `bound == kth_score` is *not* enough: the partition can
still hide a record with the same score that wins on `secondary`/`key` and
belongs ahead of the k-th record. Comparing scores alone and stopping at
`<=` silently changes the answer.

The comparison is repeated after every response, so a partition whose bound is
too tight is simply asked again. A partition that was pruned stays skipped for
the rest of the run and on later `run` calls; because the k-th score only rises
as more records merge, a bound that was strictly below it stays strictly below.

## Worked example: a late partition hiding a same-score record

`k = 3`; two early partitions fill the heap with score 100.

| rank | key | score | secondary |
| --- | --- | --- | --- |
| 1 | `a` | 100 | `aaa` |
| 2 | `b` | 100 | `aab` |
| 3 | `c` | 100 | `aac` |

The k-th score is **100**. A third partition arrives late and reports a pending
upper bound of `100`; it is hiding `x = (score=100, secondary="aab0")`.

* `bound (100) < kth (100)` is false → do **not** prune. Fetch it.
* `x` merges and ranks ahead of `b` and `c`.

Final list: `a`, `b`, `x` — `c` is displaced. An implementation that pruned on
`bound <= kth` (or compared only the scores before concluding "the top 3 are
already at 100, nothing equal can beat them") would have returned `a, b, c`
and been wrong.

By contrast, a late partition with bound `99` is pruned without a single call,
which `test_strictly_lower_bound_is_pruned_and_not_retried` asserts.

## Worked example: a candidate whose acknowledgement was lost

`k = 2`. Partition `p2` yields candidates `r2 = (50, "b")`, `r3 = (40, "c")`,
but the follow-up call that would acknowledge them raises `TimeoutError`, and
so does the next attempt. Attempt 3 re-sends the same two records and then
exhausts.

Because merging is keyed by `key`, `r2`/`r3` are delivered twice but stored
once; the retry changes neither ordering nor membership. The test compares the
result against a failure-free run and asserts equality
(`test_lost_ack_retry_is_idempotent`). A second test covers the same shape when
the reply itself is lost after the server already staged it
(`test_lost_reply_after_delivery_is_idempotent`).

## Tests

```
python3 -m unittest discover -s tests -v
```

`SoundnessTest.test_random_fan_out_matches_naive` runs 300 randomized
fan-outs with injected failures and repeated deliveries and compares against a
naive sort of all records. `test_pruned_implies_strictly_below_kth` checks the
invariant that every pruned partition's bound was strictly below the final k-th
score.
