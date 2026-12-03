"""Idempotency & deterministic out-of-order turn arrival coordinator."""

from __future__ import annotations

from dataclasses import dataclass

from voice_guard.domain.exceptions import TurnOrderingError
from voice_guard.domain.models import AuditVerdict, CallTurn


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Result of submitting a CallTurn into the idempotent ordering coordinator."""

    is_duplicate: bool
    cached_verdict: AuditVerdict | None
    ready_turns: list[CallTurn]


class _CallInbox:
    """Per-call sequencing buffer and replay deduplication state."""

    __slots__ = ("cached_verdicts", "next_expected_seq", "pending", "seen_keys")

    def __init__(self) -> None:
        self.next_expected_seq: int = 0
        self.seen_keys: set[tuple[int, str]] = set()
        self.cached_verdicts: dict[tuple[int, str], AuditVerdict] = {}
        self.pending: dict[int, CallTurn] = {}


class TurnCoordinator:
    """Deduplicates replayed turns and drains out-of-order turns in ascending turn_seq."""

    def __init__(self) -> None:
        self._calls: dict[str, _CallInbox] = {}

    @property
    def active_call_count(self) -> int:
        """Number of calls currently tracked in memory."""
        return len(self._calls)

    def pending_count(self, call_id: str) -> int:
        """Return count of buffered out-of-order turns awaiting earlier sequences."""
        inbox = self._calls.get(call_id)
        return len(inbox.pending) if inbox is not None else 0

    def ingest(self, turn: CallTurn) -> IngestResult:
        """Accept a turn, filter replays, and emit contiguous ready turns in sequence order."""
        inbox = self._calls.get(turn.call_id)
        if inbox is None:
            inbox = _CallInbox()
            self._calls[turn.call_id] = inbox

        key = (turn.turn_seq, turn.idempotency_key)
        if key in inbox.seen_keys:
            cached = inbox.cached_verdicts.get(key)
            if cached is not None:
                cached = cached.model_copy(update={"idempotent_replay": True})
            return IngestResult(is_duplicate=True, cached_verdict=cached, ready_turns=[])

        if turn.turn_seq < inbox.next_expected_seq:
            raise TurnOrderingError(
                f"Turn {turn.turn_seq} arrived after sequence {inbox.next_expected_seq} "
                f"with unseen idempotency key for call {turn.call_id}"
            )

        if turn.turn_seq in inbox.pending:
            raise TurnOrderingError(
                f"Conflicting idempotency key for buffered turn_seq={turn.turn_seq} "
                f"on call {turn.call_id}"
            )

        inbox.seen_keys.add(key)

        if turn.turn_seq == inbox.next_expected_seq:
            ready = [turn]
            inbox.next_expected_seq += 1
            while inbox.next_expected_seq in inbox.pending:
                ready.append(inbox.pending.pop(inbox.next_expected_seq))
                inbox.next_expected_seq += 1
            return IngestResult(is_duplicate=False, cached_verdict=None, ready_turns=ready)

        inbox.pending[turn.turn_seq] = turn
        return IngestResult(is_duplicate=False, cached_verdict=None, ready_turns=[])

    def record_verdict(self, turn: CallTurn, verdict: AuditVerdict) -> None:
        """Cache the authoritative verdict for a processed (turn_seq, idempotency_key)."""
        inbox = self._calls.get(turn.call_id)
        if inbox is not None:
            inbox.cached_verdicts[(turn.turn_seq, turn.idempotency_key)] = verdict

    def evict_call(self, call_id: str) -> None:
        """Release per-call coordinator state once a call is finalized."""
        self._calls.pop(call_id, None)
