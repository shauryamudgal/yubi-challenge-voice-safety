"""Tamper-evident SHA-256 hash-chained audit ledger."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from typing import Any

from voice_guard.domain.exceptions import LedgerTamperError
from voice_guard.domain.models import AuditVerdict, LedgerEntry

GENESIS_HASH: str = "0" * 64


def _canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _compute_entry_hash(
    *,
    index: int,
    timestamp_utc: datetime,
    call_id: str,
    turn_seq: int | None,
    policy_version_hash: str,
    verdict_digest: str,
    payload: dict[str, Any],
    prev_hash: str,
) -> str:
    body = {
        "index": index,
        "timestamp": timestamp_utc.astimezone(UTC).isoformat(),
        "call_id": call_id,
        "turn_seq": turn_seq,
        "policy_version_hash": policy_version_hash,
        "verdict_digest": verdict_digest,
        "payload": payload,
    }
    preimage = f"{prev_hash}|{_canonical_json(body)}"
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


class HashChainedLedger:
    """Append-only SHA-256 hash-chained compliance audit ledger."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    @property
    def entries(self) -> list[LedgerEntry]:
        """Return ledger entries in append order."""
        return self._entries

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def head_hash(self) -> str:
        """Return latest entry hash, or GENESIS_HASH when empty."""
        return self._entries[-1].entry_hash if self._entries else GENESIS_HASH

    def append(
        self,
        verdict: AuditVerdict,
        timestamp: datetime | None = None,
    ) -> LedgerEntry:
        """Append an AuditVerdict to the cryptographic hash chain."""
        index = len(self._entries)
        ts_utc = (timestamp or verdict.evaluated_at).astimezone(UTC)
        payload = verdict.model_dump(mode="json")
        verdict_digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
        prev_hash = self.head_hash
        entry_hash = _compute_entry_hash(
            index=index,
            timestamp_utc=ts_utc,
            call_id=verdict.call_id,
            turn_seq=verdict.turn_seq,
            policy_version_hash=verdict.policy_version_hash,
            verdict_digest=verdict_digest,
            payload=payload,
            prev_hash=prev_hash,
        )
        entry = LedgerEntry(
            index=index,
            timestamp=ts_utc,
            call_id=verdict.call_id,
            turn_seq=verdict.turn_seq,
            policy_version_hash=verdict.policy_version_hash,
            verdict_digest=verdict_digest,
            payload=payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._entries.append(entry)
        return entry

    def verify_chain(
        self,
        expected_length: int | None = None,
        expected_head_hash: str | None = None,
    ) -> bool:
        """Verify linkage and SHA-256 integrity of every record in the ledger."""
        for idx, entry in enumerate(self._entries):
            if entry.index != idx:
                raise LedgerTamperError(
                    f"Ledger index mismatch at position {idx}: found index={entry.index}",
                    corrupted_index=idx,
                )

            expected_prev = GENESIS_HASH if idx == 0 else self._entries[idx - 1].entry_hash
            if not hmac.compare_digest(entry.prev_hash, expected_prev):
                raise LedgerTamperError(
                    f"Ledger prev_hash broken at index {idx}",
                    corrupted_index=idx,
                )

            expected_verdict_digest = hashlib.sha256(
                _canonical_json(entry.payload).encode("utf-8")
            ).hexdigest()
            if not hmac.compare_digest(entry.verdict_digest, expected_verdict_digest):
                raise LedgerTamperError(
                    f"Ledger verdict payload tampered at index {idx}",
                    corrupted_index=idx,
                )

            expected_entry_hash = _compute_entry_hash(
                index=entry.index,
                timestamp_utc=entry.timestamp,
                call_id=entry.call_id,
                turn_seq=entry.turn_seq,
                policy_version_hash=entry.policy_version_hash,
                verdict_digest=entry.verdict_digest,
                payload=entry.payload,
                prev_hash=entry.prev_hash,
            )
            if not hmac.compare_digest(entry.entry_hash, expected_entry_hash):
                raise LedgerTamperError(
                    f"Ledger entry_hash mismatch at index {idx}",
                    corrupted_index=idx,
                )

        if expected_length is not None and len(self._entries) != expected_length:
            raise LedgerTamperError(
                f"Ledger length mismatch: expected {expected_length}, found {len(self._entries)}",
                corrupted_index=min(len(self._entries), expected_length),
            )
        if expected_head_hash is not None and not hmac.compare_digest(
            self.head_hash, expected_head_hash
        ):
            raise LedgerTamperError(
                "Ledger head_hash mismatch against committed checkpoint",
                corrupted_index=max(0, len(self._entries) - 1),
            )
        return True
