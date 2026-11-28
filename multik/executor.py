"""Multi-partition Top-K executor with staged responses, pruning and retries.

Model
-----
A query is fanned out to several partitions.  Partitions answer in stages, so
the executor can merge cheap candidate answers first and only ask the
partitions it still needs for more:

* every response carries ``items`` (records the partition claims belong to its
  own top-k) and ``upper_bound``, an upper bound on the score of everything the
  partition has **not** yielded yet;
* ``exhausted=True`` means nothing more will ever come from that partition;
* a call that fails (lost reply, timeout, lost acknowledgement) is retried
  transparently.  Retries may repeat records; the executor keys on ``key`` and
  keeps a single copy.

``run`` therefore works in rounds: fetch everything not yet finished, merge,
prune, repeat.  A partition is *finished* when it is exhausted or when its
proven upper bound is strictly below the current k-th score — from then on it
is never called again in this or any later ``run``, so its remainder is never
pulled.

Ordering
--------
The global order is ``(score desc, secondary asc, key asc)``.  ``score`` may be
any mutually comparable value (numbers, ISO-8601 dates, ...).  ``secondary`` is
the stable tie-break field (any mutually comparable value), and ``key`` must be
unique, hashable and orderable; together they make the order total, so two
records that share a score are still strictly ordered.

Why the comparison must be strict
---------------------------------
A partition may be pruned only when ``upper_bound < k-th score``.  If
``upper_bound == k-th score`` a record still hidden in it can share the k-th
record's score and win on ``secondary``/``key``, displacing it.  Pruning on
``<=`` — i.e. comparing scores alone — silently drops that record; see
``README.md`` for the worked example and ``tests/`` for the regression.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Generic, Iterable, List, Optional, Set, Tuple, TypeVar

S = TypeVar("S")
T = TypeVar("T")
K = TypeVar("K")


# --------------------------------------------------------------------------- #
# Ordering
# --------------------------------------------------------------------------- #

class _Desc(Generic[T]):
    """Wrapper inverting the comparison of an arbitrary value."""

    __slots__ = ("value",)

    def __init__(self, value: T) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Desc) and self.value == other.value

    def __lt__(self, other: "_Desc[T]") -> bool:
        return other.value < self.value  # type: ignore[operator]

    def __hash__(self) -> int:
        return hash((_Desc, self.value))

    def __repr__(self) -> str:
        return f"desc({self.value!r})"


class _Asc(Generic[T]):
    """Identity ordering; present for symmetry and explicit intent."""

    __slots__ = ("value",)

    def __init__(self, value: T) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Asc) and self.value == other.value

    def __lt__(self, other: "_Asc[T]") -> bool:
        return self.value < other.value  # type: ignore[operator]

    def __hash__(self) -> int:
        return hash((_Asc, self.value))

    def __repr__(self) -> str:
        return f"asc({self.value!r})"


@dataclass(frozen=True)
class Scored(Generic[S, K]):
    """One record: its score plus the stable tie-break fields."""

    score: S
    secondary: object
    key: K

    def order_rank(self) -> Tuple[object, object, object]:
        return (_Desc(self.score), _Asc(self.secondary), _Asc(self.key))


def order_rank(scored: Scored[S, K]) -> Tuple[object, object, object]:
    return scored.order_rank()


# --------------------------------------------------------------------------- #
# Partition responses
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Response(Generic[S, K]):
    """One reply from a partition.

    Attributes
    ----------
    items:
        Records the partition claims belong to its own top-k.  The executor
        accepts them unconditionally; it does not second-guess a partition's
        internal ranking.
    upper_bound:
        Upper bound on the score of every record this partition has *not*
        yielded yet.  ``None`` means no useful bound is available, which
        disables pruning for this partition.
    exhausted:
        The partition has yielded everything it has.
    """

    items: Tuple[Scored[S, K], ...] = ()
    upper_bound: Optional[S] = None
    exhausted: bool = False


class Partition(Generic[S, K]):
    """A partition handle.

    ``partition_id`` must be stable across retries and rounds: the executor
    keys its finished-set by it.  ``fetch`` receives a 1-based call number and
    returns a :class:`Response`; it may raise for a transient failure.  It must
    be idempotent — repeating records is fine, the executor deduplicates by
    ``key``.
    """

    def __init__(
        self,
        partition_id: str,
        fetch: Callable[[int], Response[S, K]],
        num_items: int = 1,
    ) -> None:
        self.partition_id = partition_id
        self.fetch = fetch
        self.num_items = num_items


# --------------------------------------------------------------------------- #
# Executor
# --------------------------------------------------------------------------- #

class ExecutorError(RuntimeError):
    pass


@dataclass
class _Entry(Generic[S, K]):
    scored: Scored[S, K]
    sources: Tuple[str, ...] = field(default_factory=tuple)


class TopKExecutor(Generic[S, K]):
    def __init__(self, k: int, max_retries: int = 3, max_rounds: int = 64) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if max_rounds <= 0:
            raise ValueError("max_rounds must be positive")
        self.k = k
        self.max_retries = max_retries
        self.max_rounds = max_rounds
        self._seen: Dict[K, _Entry[S, K]] = {}
        self._order: List[K] = []          # sorted keys, best first
        self._pruned: Dict[str, S] = {}    # partition -> strict upper bound
        self._exhausted: Set[str] = set()
        self.calls: Dict[str, int] = {}    # partition -> successful fetches
        self.attempts: Dict[str, int] = {}  # partition -> fetch calls, incl. failures

    # -- public API ---------------------------------------------------------

    def run(self, partitions: Iterable[Partition[S, K]]) -> List[Scored[S, K]]:
        """Fetch, merge and prune, round after round, until every partition is
        finished (exhausted) or strictly pruned.

        A partition that still has an upper bound ``>=`` the current k-th score
        is asked again: it may hide a same-score record that wins the stable
        tie-break.  A prune is strict (``<``), so any partition skipped here
        cannot change the answer.  Pruned and exhausted partitions are never
        called again, even by a later ``run``.

        NOTE: ``run`` polls unfinished partitions in rounds.  It raises after
        ``max_rounds`` rather than looping forever, so a backend that keeps
        answering "more to come" without ever yielding or exhausting is
        surfaced as an error instead of a hang.
        """
        pending = [p for p in partitions if not self.is_finished(p.partition_id)]
        rounds = 0
        while pending:
            if rounds >= self.max_rounds:
                raise ExecutorError(
                    f"top-k did not converge within {self.max_rounds} rounds"
                )
            rounds += 1
            next_pending: List[Partition[S, K]] = []
            for partition in pending:
                if self.is_finished(partition.partition_id):
                    continue
                self._step(partition)
                if not self.is_finished(partition.partition_id):
                    next_pending.append(partition)
            pending = next_pending
        self._trim()
        return self.results()

    def step(self, partition: Partition[S, K]) -> List[Scored[S, K]]:
        """Fetch one partition once and return the current top-k.

        Use this when answers are pulled lazily: feed the candidate that just
        arrived, let the executor prune with the best known k-th score, and
        skip any partition :meth:`is_finished` already reports as finished.
        """
        if not self.is_finished(partition.partition_id):
            self._step(partition)
        self._trim()
        return self.results()

    def results(self) -> List[Scored[S, K]]:
        self._trim()
        return [self._seen[key].scored for key in self._order]

    def under_filled(self) -> bool:
        """True while fewer than ``k`` distinct records are confirmed."""
        return len(self._seen) < self.k

    def is_complete(self) -> bool:
        """True when every partition the executor knows about is finished.

        Only then is the returned list guaranteed exact; a partition that
        answered with an upper bound at or above the k-th score is still
        pending.  With fewer than ``k`` records found by then, the short list
        is still exact.
        """
        known = set(self.calls) | set(self._pruned) | set(self._exhausted)
        return all(self.is_finished(pid) for pid in known)

    def kth_score(self) -> Optional[S]:
        """Score of the current k-th place, or ``None`` while under-filled."""
        self._trim()
        if len(self._seen) < self.k:
            return None
        return self._seen[self._order[-1]].scored.score

    def can_prune(self, upper_bound: S) -> bool:
        """Whether a partition with this bound is provably outside the top k.

        Requires ``k`` confirmed records and a **strict** comparison: equality
        leaves room for a same-score record that wins on the tie-break.
        """
        threshold = self.kth_score()
        if threshold is None:
            return False
        return upper_bound < threshold

    def is_pruned(self, partition_id: str) -> bool:
        """Whether a bound strictly below the k-th score excludes the partition."""
        return partition_id in self._pruned

    def is_exhausted(self, partition_id: str) -> bool:
        return partition_id in self._exhausted

    def is_finished(self, partition_id: str) -> bool:
        """Pruned or exhausted: the partition will not be called again."""
        return self.is_pruned(partition_id) or self.is_exhausted(partition_id)

    @property
    def pruned_partitions(self) -> Dict[str, S]:
        return dict(self._pruned)

    # -- internals ----------------------------------------------------------

    def _step(self, partition: Partition[S, K]) -> None:
        """Fetch one partition once and merge the response."""
        pid = partition.partition_id
        response = self._fetch_with_retry(partition)
        self.calls[pid] = self.calls.get(pid, 0) + 1
        self._absorb(pid, response)

    def _fetch_with_retry(self, partition: Partition[S, K]) -> Response[S, K]:
        pid = partition.partition_id
        last_exc: Optional[BaseException] = None
        for _ in range(self.max_retries + 1):
            self.attempts[pid] = self.attempts.get(pid, 0) + 1
            try:
                return partition.fetch(self.attempts[pid])
            except Exception as exc:  # noqa: BLE001 - transient fetch failures
                last_exc = exc
        raise ExecutorError(
            f"partition {pid!r} failed after {self.max_retries + 1} attempts"
        ) from last_exc

    def _absorb(self, partition_id: str, response: Response[S, K]) -> None:
        for scored in response.items:
            self._offer(partition_id, scored)
        # Merge first: the threshold used to prune must account for the items
        # this very response brought in.
        self._trim()
        if response.exhausted:
            self._exhausted.add(partition_id)
            return
        if response.upper_bound is not None and self.can_prune(response.upper_bound):
            previous = self._pruned.get(partition_id)
            if previous is None or response.upper_bound < previous:  # type: ignore[operator]
                # Kept so it stays skipped in later rounds and later runs; the
                # k-th score only rises as records merge, so a strict bound
                # stays strict.
                self._pruned[partition_id] = response.upper_bound

    def _offer(self, partition_id: str, scored: Scored[S, K]) -> None:
        existing = self._seen.get(scored.key)
        if existing is not None:
            # Duplicate delivery (retry or cross-partition repeat): keep the
            # best occurrence, never a second copy.
            if scored != existing.scored and order_rank(scored) < order_rank(existing.scored):
                existing.scored = scored
            existing.sources = tuple(sorted(set(existing.sources) | {partition_id}))
            return

        self._seen[scored.key] = _Entry(scored=scored, sources=(partition_id,))
        self._order.append(scored.key)

    def _trim(self) -> None:
        self._order.sort(key=lambda key: order_rank(self._seen[key].scored))
        if len(self._seen) <= self.k:
            return
        for key in self._order[self.k :]:
            del self._seen[key]
        self._order = self._order[: self.k]
