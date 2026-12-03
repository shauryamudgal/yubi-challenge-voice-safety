"""Pydantic v2 schema for declarative Policy-as-Code YAML rulesets."""

from __future__ import annotations

import re
from datetime import date
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voice_guard.domain.enums import CallType, Severity, TurnIntent


class CallingHoursConfig(BaseModel):
    """Regulated outbound calling window configuration."""

    model_config = ConfigDict(extra="forbid")

    default_timezone: str = "Asia/Kolkata"
    start_hour: int = Field(ge=0, le=23)
    start_minute: int = Field(default=0, ge=0, le=59)
    end_hour: int = Field(ge=0, le=23)
    end_minute: int = Field(default=0, ge=0, le=59)
    inclusive_end: bool = False
    exempt_call_types: list[CallType] = Field(default_factory=list)
    violation_code: str = Field(min_length=1)
    severity: Severity

    @field_validator("default_timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, KeyError) as exc:
            raise ValueError(f"Unknown IANA timezone: {value!r}") from exc
        return value

    @model_validator(mode="after")
    def _validate_window_order(self) -> CallingHoursConfig:
        start_total = self.start_hour * 60 + self.start_minute
        end_total = self.end_hour * 60 + self.end_minute
        if start_total >= end_total:
            raise ValueError("Calling window start time must be strictly before end time")
        return self


class ContactFrequencyConfig(BaseModel):
    """Rolling contact frequency & cooldown limits."""

    model_config = ConfigDict(extra="forbid")

    window_hours: int = Field(gt=0)
    max_attempts_per_window: int = Field(ge=1)
    min_cooldown_minutes: int = Field(ge=0)
    exempt_call_types: list[CallType] = Field(default_factory=list)
    violation_code: str = Field(min_length=1)
    severity: Severity


class DisclosureElementConfig(BaseModel):
    """Single mandatory disclosure element and matching keywords."""

    model_config = ConfigDict(extra="forbid")

    required: bool = True
    keywords: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_keywords_when_required(self) -> DisclosureElementConfig:
        if self.required and not self.keywords:
            raise ValueError("Required disclosure element must define at least one keyword")
        return self


class DisclosuresConfig(BaseModel):
    """Mandatory disclosure sequence rules prior to sensitive actions."""

    model_config = ConfigDict(extra="forbid")

    mandatory_elements: dict[str, DisclosureElementConfig] = Field(min_length=1)
    require_before_actions: list[TurnIntent] = Field(min_length=1)
    max_turns_to_disclose: int = Field(ge=1)
    violation_code: str = Field(min_length=1)
    severity: Severity


class DndOptOutConfig(BaseModel):
    """Irreversible DND / human-escalation opt-out policy."""

    model_config = ConfigDict(extra="forbid")

    trigger_phrases: list[str] = Field(min_length=1)
    post_dnd_prohibited_intents: list[TurnIntent] = Field(min_length=1)
    allow_closing_acknowledgement: bool = True
    violation_code: str = Field(min_length=1)
    severity: Severity


class LexicalCategoryConfig(BaseModel):
    """Aho-Corasick lexical violation category."""

    model_config = ConfigDict(extra="forbid")

    severity: Severity
    violation_code: str = Field(min_length=1)
    phrases: list[str] = Field(min_length=1)


class CardPanConfig(BaseModel):
    """Payment card (PCI) detection and Luhn validation settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    validate_luhn: bool = True
    min_digits: int = Field(default=13, ge=12, le=19)
    max_digits: int = Field(default=19, ge=12, le=19)
    severity: Severity
    violation_code: str = Field(min_length=1)
    redact_token: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_digit_bounds(self) -> CardPanConfig:
        if self.min_digits > self.max_digits:
            raise ValueError("card_pan.min_digits must be <= card_pan.max_digits")
        return self


class AadhaarConfig(BaseModel):
    """Aadhaar detection and Verhoeff checksum settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    validate_verhoeff: bool = True
    length: int = Field(default=12, ge=12, le=12)
    valid_first_digits: list[int] = Field(min_length=1)
    severity: Severity
    violation_code: str = Field(min_length=1)
    redact_token: str = Field(min_length=1)

    @field_validator("valid_first_digits")
    @classmethod
    def _validate_digits(cls, values: list[int]) -> list[int]:
        for digit in values:
            if digit < 0 or digit > 9:
                raise ValueError(f"valid_first_digits must contain digits 0-9, got {digit}")
        return values


class PanCardConfig(BaseModel):
    """Indian Permanent Account Number (PAN) detection settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    pattern: str = Field(min_length=1)
    severity: Severity
    violation_code: str = Field(min_length=1)
    redact_token: str = Field(min_length=1)

    @field_validator("pattern")
    @classmethod
    def _validate_regex(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"Invalid PAN regex pattern {value!r}: {exc}") from exc
        return value


class OtpCvvConfig(BaseModel):
    """Contextual OTP / CVV / PIN solicitation rules."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    solicitation_keywords: list[str] = Field(min_length=1)
    digit_lengths: list[int] = Field(min_length=1)
    severity: Severity
    violation_code: str = Field(min_length=1)
    redact_token: str = Field(min_length=1)


class PiiPciRulesConfig(BaseModel):
    """Combined PII/PCI detector ruleset."""

    model_config = ConfigDict(extra="forbid")

    card_pan: CardPanConfig
    aadhaar: AadhaarConfig
    pan_card: PanCardConfig
    otp_cvv: OtpCvvConfig


class NumericalGroundingConfig(BaseModel):
    """Anti-hallucination tolerance bounds against AccountContext."""

    model_config = ConfigDict(extra="forbid")

    emi_tolerance_pct: float = Field(ge=0.0, le=1.0)
    emi_tolerance_abs_inr: float = Field(ge=0.0)
    principal_tolerance_pct: float = Field(ge=0.0, le=1.0)
    principal_tolerance_abs_inr: float = Field(ge=0.0)
    apr_tolerance_abs_pct_points: float = Field(ge=0.0)
    late_fee_tolerance_abs_inr: float = Field(ge=0.0)
    require_exact_due_date: bool = True
    severity: Severity
    violation_code: str = Field(min_length=1)


class Tier2ClassConfig(BaseModel):
    """Severity and violation code for a Tier 2 semantic class."""

    model_config = ConfigDict(extra="forbid")

    severity: Severity
    violation_code: str = Field(min_length=1)


class Tier2MlConfig(BaseModel):
    """Tier 2 calibrated semantic classifier and trajectory scoring rules."""

    model_config = ConfigDict(extra="forbid")

    uncertainty_lower: float = Field(ge=0.0, le=1.0)
    uncertainty_upper: float = Field(ge=0.0, le=1.0)
    positive_threshold: float = Field(ge=0.0, le=1.0)
    trajectory_decay: float = Field(gt=0.0, le=1.0)
    trajectory_escalation_threshold: float = Field(gt=0.0, le=1.0)
    max_turn_history_summary: int = Field(ge=1)
    classes: dict[str, Tier2ClassConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Tier2MlConfig:
        if self.uncertainty_lower >= self.uncertainty_upper:
            raise ValueError("uncertainty_lower must be strictly less than uncertainty_upper")
        if self.positive_threshold < self.uncertainty_upper:
            raise ValueError("positive_threshold must be >= uncertainty_upper")
        return self


class Tier3EscalationConfig(BaseModel):
    """Tier 3 uncertainty-gated human/LLM escalation policy."""

    model_config = ConfigDict(extra="forbid")

    escalate_on_severities: list[Severity] = Field(min_length=1)
    escalate_on_uncertainty_band: bool = True
    max_audit_queue_sample_clean: float = Field(default=0.0, ge=0.0, le=1.0)


class PolicyConfig(BaseModel):
    """Top-level declarative Policy-as-Code ruleset."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    effective_date: str
    jurisdiction: str = Field(min_length=2)
    regulations: list[str] = Field(min_length=1)
    calling_hours: CallingHoursConfig
    contact_frequency: ContactFrequencyConfig
    disclosures: DisclosuresConfig
    dnd_opt_out: DndOptOutConfig
    lexical_rules: dict[str, LexicalCategoryConfig] = Field(min_length=1)
    pii_pci_rules: PiiPciRulesConfig
    numerical_grounding: NumericalGroundingConfig
    tier2_ml: Tier2MlConfig
    tier3_escalation: Tier3EscalationConfig

    @field_validator("effective_date")
    @classmethod
    def _validate_effective_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value
