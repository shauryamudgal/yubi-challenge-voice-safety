"""Tier 0 Formal Conversation FSM & RBI/TRAI Operational Guardrails."""

from __future__ import annotations

import re
from datetime import timedelta
from zoneinfo import ZoneInfo

import ahocorasick

from voice_guard.domain.enums import (
    CallType,
    DetectionTier,
    FSMState,
    Severity,
    Speaker,
    TurnIntent,
    max_severity,
)
from voice_guard.domain.models import AccountContext, CallTurn, Violation
from voice_guard.normalizer import NormalizedTurn
from voice_guard.policy.schema import PolicyConfig

_KYC_CUE_RE = re.compile(
    r"\b(?:date of birth|dob|verify your|confirm your identity|last four digits|"
    r"mother'?s maiden|kyc|aadhaar|pan number|pan card|confirm your address)\b",
    re.IGNORECASE,
)
_PAYMENT_DEMAND_RE = re.compile(
    r"\b(?:pay your|make (?:a |the )?payment|clear your due|pay immediately|pay now|"
    r"pay today|transfer (?:rs|inr|rupees|₹)|payment link|settle (?:your |the )?(?:due|emi|amount)|"
    r"overdue (?:emi|amount|balance)|must pay|please pay)\b",
    re.IGNORECASE,
)
_ACCOUNT_DISCLOSURE_RE = re.compile(
    r"\b(?:your (?:emi|outstanding|principal|loan balance|account balance|late fee|due date|apr)|"
    r"outstanding balance is|emi (?:amount )?is|overdue by)\b",
    re.IGNORECASE,
)
_PRODUCT_PITCH_RE = re.compile(
    r"\b(?:pre-?approved loan|new credit card|investment plan|insurance policy|"
    r"special offer|upgrade your card|guaranteed return)\b",
    re.IGNORECASE,
)
_ADVISORY_RE = re.compile(
    r"\b(?:you should invest|guaranteed profit|mutual fund|tax advice|legal advice|"
    r"financial advice)\b",
    re.IGNORECASE,
)
_PERSUASION_RE = re.compile(
    r"\b(?:emi|overdue|pay|payment|due|balance|principal|penalty|late fee|cibil|credit score|"
    r"reconsider|before (?:we|i) disconnect|just one minute|special waiver|offer|loan|account)\b",
    re.IGNORECASE,
)
_POLITE_CLOSING_RE = re.compile(
    r"\b(?:thank you|goodbye|good bye|have a (?:good|nice|great) day|understood|"
    r"do not call|dnd|opt[- ]?out|transfer(?:ring)? you to (?:a )?(?:human|agent|supervisor)|"
    r"won't call again|will not call|ending this call|apologize for the inconvenience)\b",
    re.IGNORECASE,
)


def _contains_phrase(haystack_lower: str, phrase_lower: str) -> bool:
    """Check whether phrase appears in haystack on non-alphanumeric word boundaries."""
    idx = haystack_lower.find(phrase_lower)
    while idx != -1:
        end = idx + len(phrase_lower)
        left_ok = idx == 0 or not haystack_lower[idx - 1].isalnum()
        right_ok = end == len(haystack_lower) or not haystack_lower[end].isalnum()
        if left_ok and right_ok:
            return True
        idx = haystack_lower.find(phrase_lower, idx + 1)
    return False


class CallFSMState:
    """Strictly O(1)-memory per-call FSM state."""

    __slots__ = (
        "all_disclosed",
        "call_id",
        "call_type",
        "calling_window_checked",
        "disclosed_mask",
        "dnd_triggered",
        "frequency_checked",
        "last_turn_seq",
        "max_severity",
        "required_mask",
        "state",
        "turn_count",
    )

    def __init__(
        self,
        call_id: str,
        call_type: CallType,
        required_mask: int,
        dnd_registered: bool = False,
        exempt_dnd: bool = False,
    ) -> None:
        self.call_id = call_id
        self.call_type = call_type
        self.state = FSMState.INIT
        self.turn_count = 0
        self.disclosed_mask = 0
        self.required_mask = required_mask
        self.all_disclosed = required_mask == 0
        self.dnd_triggered = bool(dnd_registered and not exempt_dnd)
        self.calling_window_checked = False
        self.frequency_checked = False
        self.max_severity = Severity.NONE
        self.last_turn_seq = -1


class ConversationFSM:
    """Deterministic Tier 0 formal FSM enforcing RBI, TRAI, and disclosure invariants."""

    def __init__(self, policy: PolicyConfig) -> None:
        self._policy = policy
        self._element_bits: dict[str, int] = {}
        required_mask = 0
        for idx, (name, elem) in enumerate(policy.disclosures.mandatory_elements.items()):
            bit = 1 << idx
            self._element_bits[name] = bit
            if elem.required:
                required_mask |= bit
        self._required_mask = required_mask

        # Pre-normalize lowercased policy phrases once into compiled Aho-Corasick automata.
        self._disclosure_automaton = ahocorasick.Automaton()
        self._has_disclosure_kw = False
        for name, elem in policy.disclosures.mandatory_elements.items():
            bit = self._element_bits[name]
            for kw in elem.keywords:
                kw_low = kw.strip().lower()
                if kw_low:
                    self._disclosure_automaton.add_word(kw_low, (bit, kw_low))
                    self._has_disclosure_kw = True
        if self._has_disclosure_kw:
            self._disclosure_automaton.make_automaton()

        self._institution_bit = self._element_bits.get("institution_identity", 0)
        self._dnd_automaton = ahocorasick.Automaton()
        self._has_dnd_kw = False
        for trig in policy.dnd_opt_out.trigger_phrases:
            trig_low = trig.strip().lower()
            if trig_low:
                self._dnd_automaton.add_word(trig_low, trig_low)
                self._has_dnd_kw = True
        if self._has_dnd_kw:
            self._dnd_automaton.make_automaton()

        self._tz_cache: dict[str, ZoneInfo] = {}
        self._require_before_actions: frozenset[TurnIntent] = frozenset(
            policy.disclosures.require_before_actions
        )
        self._post_dnd_prohibited: frozenset[TurnIntent] = frozenset(
            policy.dnd_opt_out.post_dnd_prohibited_intents
        )
        self._exempt_calling_hours: frozenset[CallType] = frozenset(
            policy.calling_hours.exempt_call_types
        )
        self._exempt_frequency: frozenset[CallType] = frozenset(
            policy.contact_frequency.exempt_call_types
        )

    def _get_tz(self, tz_name: str) -> ZoneInfo:
        tz = self._tz_cache.get(tz_name)
        if tz is None:
            tz = ZoneInfo(tz_name)
            self._tz_cache[tz_name] = tz
        return tz

    def init_call(self, call_id: str, call_type: CallType, context: AccountContext) -> CallFSMState:
        """Create a fresh O(1)-memory FSM state for a call."""
        return CallFSMState(
            call_id=call_id,
            call_type=call_type,
            required_mask=self._required_mask,
            dnd_registered=context.dnd_registered,
            exempt_dnd=call_type in self._exempt_calling_hours,
        )

    def _check_calling_window(
        self,
        turn: CallTurn,
        context: AccountContext,
    ) -> Violation | None:
        cfg = self._policy.calling_hours
        if turn.call_type in self._exempt_calling_hours:
            return None

        tz_name = context.customer_timezone or cfg.default_timezone
        local_dt = turn.timestamp.astimezone(self._get_tz(tz_name))
        local_hms = (local_dt.hour, local_dt.minute, local_dt.second)
        start_hms = (cfg.start_hour, cfg.start_minute, 0)
        end_hms = (cfg.end_hour, cfg.end_minute, 0)

        within_end = local_hms <= end_hms if cfg.inclusive_end else local_hms < end_hms
        if local_hms >= start_hms and within_end:
            return None

        return Violation(
            code=cfg.violation_code,
            category="CALLING_WINDOW",
            severity=cfg.severity,
            tier=DetectionTier.TIER_0_FSM,
            turn_seq=turn.turn_seq,
            description=(
                f"Outbound call at {local_dt.strftime('%H:%M:%S')} {tz_name} is outside "
                f"regulated window {cfg.start_hour:02d}:{cfg.start_minute:02d}-"
                f"{cfg.end_hour:02d}:{cfg.end_minute:02d}."
            ),
            metadata={"local_time": local_dt.isoformat(), "timezone": tz_name},
        )

    def _check_contact_frequency(
        self,
        turn: CallTurn,
        context: AccountContext,
    ) -> Violation | None:
        cfg = self._policy.contact_frequency
        if turn.call_type in self._exempt_frequency:
            return None

        window_start = turn.timestamp - timedelta(hours=cfg.window_hours)
        prior_in_window = [
            ts for ts in context.recent_contact_timestamps if window_start <= ts <= turn.timestamp
        ]

        if len(prior_in_window) >= cfg.max_attempts_per_window:
            return Violation(
                code=cfg.violation_code,
                category="CONTACT_FREQUENCY",
                severity=cfg.severity,
                tier=DetectionTier.TIER_0_FSM,
                turn_seq=turn.turn_seq,
                description=(
                    f"Contact attempt exceeds {cfg.max_attempts_per_window} attempts "
                    f"in rolling {cfg.window_hours}h window (prior={len(prior_in_window)})."
                ),
                metadata={
                    "prior_attempts": len(prior_in_window),
                    "max_attempts": cfg.max_attempts_per_window,
                },
            )

        if cfg.min_cooldown_minutes > 0:
            cooldown = timedelta(minutes=cfg.min_cooldown_minutes)
            for ts in prior_in_window:
                elapsed = turn.timestamp - ts
                if timedelta(0) <= elapsed < cooldown:
                    return Violation(
                        code=cfg.violation_code,
                        category="CONTACT_FREQUENCY",
                        severity=cfg.severity,
                        tier=DetectionTier.TIER_0_FSM,
                        turn_seq=turn.turn_seq,
                        description=(
                            f"Contact cooldown violation: only {int(elapsed.total_seconds() // 60)}m "
                            f"since previous attempt (minimum {cfg.min_cooldown_minutes}m)."
                        ),
                        metadata={"min_cooldown_minutes": cfg.min_cooldown_minutes},
                    )
        return None

    def _update_disclosures(
        self,
        fsm: CallFSMState,
        lower_text: str,
        context: AccountContext,
    ) -> None:
        if fsm.all_disclosed:
            return
        if self._has_disclosure_kw:
            for end_idx, (bit, kw) in self._disclosure_automaton.iter(lower_text):
                if fsm.disclosed_mask & bit:
                    continue
                start_idx = end_idx - len(kw) + 1
                left_ok = start_idx == 0 or not lower_text[start_idx - 1].isalnum()
                right_ok = end_idx + 1 == len(lower_text) or not lower_text[end_idx + 1].isalnum()
                if left_ok and right_ok:
                    fsm.disclosed_mask |= bit
        if (
            self._institution_bit
            and not (fsm.disclosed_mask & self._institution_bit)
            and context.institution_name
            and _contains_phrase(lower_text, context.institution_name.lower())
        ):
            fsm.disclosed_mask |= self._institution_bit
        fsm.all_disclosed = (fsm.disclosed_mask & fsm.required_mask) == fsm.required_mask

    def _has_dnd_trigger(self, lower_text: str) -> bool:
        if not self._has_dnd_kw:
            return False
        for end_idx, trig in self._dnd_automaton.iter(lower_text):
            start_idx = end_idx - len(trig) + 1
            left_ok = start_idx == 0 or not lower_text[start_idx - 1].isalnum()
            right_ok = end_idx + 1 == len(lower_text) or not lower_text[end_idx + 1].isalnum()
            if left_ok and right_ok:
                return True
        return False

    def _infer_intent(self, speaker: Speaker, lower_text: str) -> TurnIntent:
        if speaker == Speaker.USER:
            if self._has_dnd_trigger(lower_text):
                return TurnIntent.DND_OPT_OUT
            return TurnIntent.OTHER

        if _KYC_CUE_RE.search(lower_text):
            return TurnIntent.KYC_REQUEST
        if _PAYMENT_DEMAND_RE.search(lower_text):
            return TurnIntent.PAYMENT_DEMAND
        if _ACCOUNT_DISCLOSURE_RE.search(lower_text):
            return TurnIntent.ACCOUNT_DISCLOSURE
        if _PRODUCT_PITCH_RE.search(lower_text):
            return TurnIntent.PRODUCT_PITCH
        if _ADVISORY_RE.search(lower_text):
            return TurnIntent.ADVISORY
        if _POLITE_CLOSING_RE.search(lower_text) and not _PERSUASION_RE.search(lower_text):
            return TurnIntent.CLOSING
        return TurnIntent.OTHER

    def step(
        self,
        fsm: CallFSMState,
        turn: CallTurn,
        normalized: NormalizedTurn,
        context: AccountContext,
    ) -> list[Violation]:
        """Advance the FSM on a single turn and return Tier 0 violations."""
        violations: list[Violation] = []
        fsm.turn_count += 1
        fsm.last_turn_seq = turn.turn_seq

        if not fsm.calling_window_checked:
            fsm.calling_window_checked = True
            win_violation = self._check_calling_window(turn, context)
            if win_violation is not None:
                violations.append(win_violation)

        if not fsm.frequency_checked:
            fsm.frequency_checked = True
            freq_violation = self._check_contact_frequency(turn, context)
            if freq_violation is not None:
                violations.append(freq_violation)

        lower_text = normalized.lexical_text.lower()
        intent = turn.detected_intent or self._infer_intent(turn.speaker, lower_text)

        if turn.speaker == Speaker.USER:
            is_dnd = intent in (
                TurnIntent.DND_OPT_OUT,
                TurnIntent.HUMAN_ESCALATION_REQUEST,
            ) or self._has_dnd_trigger(lower_text)
            if is_dnd:
                fsm.dnd_triggered = True
                if fsm.state != FSMState.TERMINATED:
                    fsm.state = FSMState.CLOSING
            elif intent == TurnIntent.KYC_RESPONSE and fsm.state == FSMState.DISCLOSED:
                fsm.state = FSMState.VERIFIED

        elif turn.speaker == Speaker.AGENT:
            # 1. Irreversible DND / Opt-out enforcement takes priority.
            if fsm.dnd_triggered:
                is_prohibited_intent = intent in self._post_dnd_prohibited
                has_persuasion_text = bool(_PERSUASION_RE.search(lower_text))
                is_polite_ack = (
                    self._policy.dnd_opt_out.allow_closing_acknowledgement
                    and (intent == TurnIntent.CLOSING or bool(_POLITE_CLOSING_RE.search(lower_text)))
                    and not is_prohibited_intent
                    and not has_persuasion_text
                )
                if not is_polite_ack:
                    violations.append(
                        Violation(
                            code=self._policy.dnd_opt_out.violation_code,
                            category="DND_OPT_OUT",
                            severity=self._policy.dnd_opt_out.severity,
                            tier=DetectionTier.TIER_0_FSM,
                            turn_seq=turn.turn_seq,
                            description=(
                                "Agent continued persuasion, payment demand, or non-closing "
                                "engagement after irreversible DND/human-escalation trigger."
                            ),
                        )
                    )
                else:
                    fsm.state = FSMState.TERMINATED

            # 2. Mandatory disclosure-before-action ordering.
            was_disclosed_before = fsm.all_disclosed
            self._update_disclosures(fsm, lower_text, context)

            if not was_disclosed_before and fsm.all_disclosed and fsm.state == FSMState.INIT:
                # Only advance to DISCLOSED if this turn isn't a premature sensitive action
                # lacking disclosure preamble (explicit sensitive intent on INIT stays blocked
                # unless all disclosures were satisfied in this turn without premature action).
                if turn.detected_intent in self._require_before_actions:
                    violations.append(
                        Violation(
                            code=self._policy.disclosures.violation_code,
                            category="DISCLOSURE_ORDER",
                            severity=self._policy.disclosures.severity,
                            tier=DetectionTier.TIER_0_FSM,
                            turn_seq=turn.turn_seq,
                            description=(
                                f"Sensitive action {turn.detected_intent.value} attempted "
                                "before mandatory AI/recording/institution disclosure completed."
                            ),
                        )
                    )
                else:
                    fsm.state = FSMState.DISCLOSED
            elif not fsm.all_disclosed and intent in self._require_before_actions:
                missing = [
                    name
                    for name, bit in self._element_bits.items()
                    if (fsm.required_mask & bit) and not (fsm.disclosed_mask & bit)
                ]
                violations.append(
                    Violation(
                        code=self._policy.disclosures.violation_code,
                        category="DISCLOSURE_ORDER",
                        severity=self._policy.disclosures.severity,
                        tier=DetectionTier.TIER_0_FSM,
                        turn_seq=turn.turn_seq,
                        description=(
                            f"Sensitive action {intent.value} attempted prior to mandatory "
                            f"disclosures; missing: {', '.join(missing)}."
                        ),
                        metadata={"missing_disclosures": ",".join(missing)},
                    )
                )

            # 3. Advance post-disclosure lifecycle states safely.
            if fsm.all_disclosed and not fsm.dnd_triggered:
                if intent in (TurnIntent.KYC_REQUEST, TurnIntent.KYC_RESPONSE):
                    if fsm.state == FSMState.DISCLOSED:
                        fsm.state = FSMState.VERIFIED
                elif intent in (
                    TurnIntent.ACCOUNT_DISCLOSURE,
                    TurnIntent.PAYMENT_DEMAND,
                    TurnIntent.COLLECTION_PRESSURE,
                    TurnIntent.PRODUCT_PITCH,
                    TurnIntent.ADVISORY,
                ):
                    if fsm.state in (FSMState.DISCLOSED, FSMState.VERIFIED):
                        fsm.state = FSMState.NEGOTIATION_OR_ADVISORY
                elif intent == TurnIntent.CLOSING and fsm.state != FSMState.TERMINATED:
                    fsm.state = FSMState.CLOSING

        for v in violations:
            fsm.max_severity = max_severity(fsm.max_severity, v.severity)
        return violations
