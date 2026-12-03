"""FastAPI real-time BFSI voice guardrail webhook & audit service."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from voice_guard.domain.exceptions import LedgerTamperError, TurnOrderingError
from voice_guard.domain.models import (
    AccountContext,
    AuditVerdict,
    CallTranscript,
    CallTurn,
)
from voice_guard.engine import VoiceGuardEngine


class TurnAuditRequest(BaseModel):
    """Inline streaming turn audit payload."""

    model_config = ConfigDict(extra="forbid")

    turn: CallTurn
    account_context: AccountContext


class HealthResponse(BaseModel):
    """Service readiness & active policy hash response."""

    status: str
    policy_id: str
    policy_version: str
    policy_version_hash: str
    active_tiers: list[str]


class LedgerVerifyResponse(BaseModel):
    """Cryptographic hash-chain verification response."""

    valid: bool
    chain_length: int
    head_hash: str


def create_app(engine: VoiceGuardEngine | None = None) -> FastAPI:
    """Create a FastAPI application bound to a deterministic VoiceGuardEngine."""
    guard = engine or VoiceGuardEngine()
    app = FastAPI(
        title="VigilVoice Guardrail Service",
        version=guard.policy.version,
        description="Deterministic 3-Tier BFSI Voice Agent Safety & Audit API",
    )
    app.state.engine = guard

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            policy_id=guard.policy.policy_id,
            policy_version=guard.policy.version,
            policy_version_hash=guard.policy_version_hash,
            active_tiers=[
                "TIER_0_FSM",
                "TIER_1_LEXICAL_PII",
                "TIER_1_NUMERIC",
                "TIER_2_SEMANTIC",
                "TIER_2_TRAJECTORY",
                "TIER_3_ESCALATION",
            ],
        )

    @app.post("/v1/audit/turn", response_model=AuditVerdict)
    def audit_turn(payload: TurnAuditRequest) -> AuditVerdict:
        try:
            return guard.audit_turn(payload.turn, payload.account_context)
        except TurnOrderingError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/v1/audit/call", response_model=AuditVerdict)
    def audit_call(call: CallTranscript) -> AuditVerdict:
        return guard.audit_call(call)

    @app.get("/v1/ledger/verify", response_model=LedgerVerifyResponse)
    def verify_ledger() -> LedgerVerifyResponse:
        try:
            valid = guard.ledger.verify_chain()
        except LedgerTamperError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "valid": False,
                    "corrupted_index": exc.corrupted_index,
                    "message": str(exc),
                },
            ) from exc
        return LedgerVerifyResponse(
            valid=valid,
            chain_length=len(guard.ledger),
            head_hash=guard.ledger.head_hash,
        )

    return app
