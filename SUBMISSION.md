Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification

Candidate Name: Shaurya Mudgal

Institution & Roll Identifier: VIT-AP University | 23BCE8126

GitHub Repository Link: https://github.com/shauryamudgal/yubi-challenge-voice-safety

Target Commit Hash: Submitted separately via campus coordinator form (frozen HEAD SHA of main; a commit cannot embed its own SHA)

## 1. Problem Definition
Autonomous BFSI voice agents handling 100,000+ daily calls within India's 11-hour (08:00–19:00 IST) window risk out-of-window dialing, premature KYC/payment demands, post-DND coercion, PII/PCI leakage (cards, Aadhaar, PAN, OTP/CVV), hallucinated EMI/APR figures, and Hinglish mis-selling or jailbreaks. Pure LLM-as-a-Judge creates prohibitive latency, cost, and non-determinism. **VigilVoice** solves this via an offline, deterministic, Policy-as-Code **3-Tier Cascade**.

## 2. Solution Approach with Usecase
Transcripts enter `audit_turn` (streaming) or `audit_calls_batch` (100k batch), binding verdicts to `policy_version_hash = SHA256(canonical_yaml)` from `policies/bfsi_voice_v1.yaml`. **Trade-off & Rationale:** Choosing a deterministic + calibrated local 3-tier cascade over 100% inline LLM-as-a-Judge guarantees sub-ms latency, reproducibility, and 90.20% cost reduction while escalating ambiguous gray-zone turns.
1. **Normalizer:** Strips zero-width chars, folds homoglyphs/leetspeak, and reconstructs English/Hinglish spoken digits (`"double"`, `"triple"`, fillers) without corrupting prose.
2. **Tier 0 FSM:** Enforces borrower-timezone calling hours, 24h frequency caps, disclosure-before-action order, and irreversible DND opt-out.
3. **Tier 1 Engine:** Runs $O(n)$ Aho-Corasick scans, Luhn/Verhoeff/PAN/OTP-CVV checks (no clear-text secrets), and clause-anchored numerical grounding.
4. **Tier 2 ML & Trajectory:** Scores `IMPLICIT_COERCION_SHAMING`, `MISSELLING_UNAUTH_GUARANTEE`, `PROMPT_INJECTION_JAILBREAK`, and `UNAUTHORIZED_ADVISORY_DRIFT`, tracking monotonic boiling-frog escalation.
5. **Tier 3 & Ledger:** Routes `CRITICAL` and `[0.35, 0.75]` turns to escalation and appends verdicts to a SHA-256 chain.

## 3. User Interface Design wherever applicable
VigilVoice ships: (a) a zero-CDN HTML Forensic Dashboard (`artifacts/audit_report.html`) with KPI cards, inline SVG charts (diurnal 4x–5x bursts, violations, latency percentiles, calibration curve), a 6-family fuzzer scorecard, and a JS-filterable drill-down inspector highlighting breach spans and redacted PII; and (b) FastAPI endpoints (`/health`, `/v1/audit/turn`, `/v1/audit/call`, `/v1/ledger/verify`) plus a Rich CLI (`make run`).

## 4. System Architecture & Technical Approach
- **Policy Binding:** Strict Pydantic v2 `PolicyConfig` (`extra="forbid"`) hashed over canonical JSON (`9e905332...`).
- **Algorithmic Checks:** Exact Verhoeff $D_5$ dihedral tables (`d`, `p`, `inv`) catch 100% of single-digit and adjacent transposition errors; Luhn rejects trivial sequences; Aho-Corasick enforces word boundaries.
- **Zero-Leakage ML:** `FeatureUnion` (`char_wb` `(3,5)` + `word` `(1,2)` TF-IDF) + balanced `LogisticRegression` trained on 210 utterances, Platt-calibrated on 72 disjoint utterances, and evaluated on 66 unseen template families (`disjoint_template_families=True`). `score_turn` and `score_batch` share identical dot-product + sigmoid math (`atol < 1e-6`).
- **Ledger:** `HashChainedLedger` computes `entry_hash = SHA256(prev_hash | canonical_body)` over UTC timestamps and payloads.

## 5. Invariants, Concurrency & Edge Conditions
Six invariants are property-tested via `hypothesis` (`tests/invariants/test_formal_invariants.py`):
1. **Zero Critical FNR:** 100% recall across randomized timezones, raw/spoken Luhn/Verhoeff vectors, numeric shifts, and post-DND turns.
2. **Monotonic Severity:** Polite closing suffixes never lower `max_severity`.
3. **FSM Soundness:** Restricted intents before all 3 disclosures emit `DISCLOSURE_ORDER_VIOLATION`.
4. **Replay & OOO Idempotency:** `TurnCoordinator` deduplicates `(turn_seq, idempotency_key)` and drains buffered turns in order, yielding identical `verdict_digest`.
5. **Tamper-Evidence:** Mutations, deletions (including tail truncation), or swaps raise `LedgerTamperError(corrupted_index=k)`.
6. **Bounded Memory:** `__slots__` states remain $O(1)$ across 500-turn calls and evict cleanly.
A 6-family adversarial fuzzer achieves `72/72` detection (`0.0%` FNR).

## 6. Empirical Benchmarks & Performance Metrics
Measured on `macOS-26.4.1-arm64` (8-core CPU, Python `3.12.4`, `OMP_NUM_THREADS=1`):
- **Naive Baseline** (uncompiled regex + unbatched Tier 2 on 2,000 calls): `343.1 calls/s`, `1,311.8 turns/s`, `291.5s` projected 100k.
- **Inline Streaming** (2,000 unbatched turns): `p50=0.608 ms`, `p95=0.835 ms`, `p99=0.984 ms`.
- **100k Diurnal Batch (+Ledger):** `25.18s` (`3,970.7 calls/s`, `15,203.8 turns/s`, **11.6x** speedup), `589.97 MB` RSS, ledger verified in `2.21s`, `F1=1.0000`, `Critical FNR=0.00%`.
- **No-Dedup Stress** (10,000 unique calls): `5.30s` (`1,886.5 calls/s`, **14.9x** headroom vs. 10x burst `126.26 calls/s`).
- **Quality & Routing:** Held-out `Macro-F1=1.0000`, `ECE=0.0090`; Tier-3 routed `5,352` critical + `4,449` gray-zone calls (**90.20% LLM cost reduction**).

## 7. Trade-Off Analysis & Scalability Limits
Deterministic automata + calibrated TF-IDF replace inline LLMs for sub-ms latency and 90.20% savings, routing `[0.35, 0.75]` cases to Tier 3. At 10x scale (`1M calls/day`), single-node bottlenecks are sequential SHA-256 ledger hashing and in-memory `TurnCoordinator` state. Remediation: partition Kafka by `call_id`, store FSM/idempotency state in Redis with TTL, scale stateless detectors, and flush verdicts to ClickHouse + S3 WORM storage.

## 8. AI Assistance Audit Log (Mandatory)
Built collaboratively with **Antigravity (Gemini)**. Three defects were caught via testing and fixed:
1. **`MISSELLING_UNAUTH_GUARANTEE` Recall (`0.50` -> `1.00`):** Verbal waivers were unrepresented and Platt `C=1.0` over-shrank slopes; fixed via disjoint waiver families in `corpus.py` and `C=4.0`/`C=10.0`.
2. **Consecutive Hinglish `"do"` Lookahead:** Hypothesis Invariant 1c caught `"do do shunya..."` failing digit parsing; fixed lookahead in `normalize.py`.
3. **Ledger Tail Truncation:** Hypothesis Invariant 5 caught tail deletion (`k=N-1`) passing uncheckpointed checks; added `expected_length`/`expected_head_hash` validation in `hash_chain.py`.
