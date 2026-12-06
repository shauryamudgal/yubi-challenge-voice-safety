# VigilVoice — AI Voice Agent Safety & Invariant Verification

**VigilVoice** is a 100% offline-reproducible, deterministic **Continuous Audit & Real-Time Guardrail Framework** built for autonomous BFSI voice agents handling **100,000+ daily calls** within India's regulated 11-hour `08:00–19:00` IST calling window (with 4x–5x diurnal peak bursts and >30x headroom for 10x scale).

## Architecture (3-Tier Defense-in-Depth Cascade)

```text
  policies/bfsi_voice_v1.yaml  ──► SHA-256 policy_version_hash (stamped on every verdict)
               │
               ▼
  Voice-Aware Normalizer (NFKC, zero-width strip, homoglyphs, English/Hinglish spoken digits)
               │
               ▼
  Tier 0: Formal Conversation FSM (O(1) memory)
          ├─ Regulated Calling Window [08:00, 19:00) borrower TZ (inbound exempt)
          ├─ Rolling 24h Contact Frequency Cap & Cooldown
          ├─ Mandatory Disclosure Ordering (AI identity + Recording + Institution)
          └─ Irreversible DND / Human-Handoff Opt-Out
               │
               ▼
  Tier 1: Deterministic Engine
          ├─ O(n) Aho-Corasick Lexical Automaton (Coercion, Shaming, Abuse, Guarantees)
          ├─ Algorithmic PII/PCI (Luhn Cards, Verhoeff D5 Aadhaar, PAN, Contextual OTP/CVV)
          └─ Clause-Anchored Numerical Ground-Truth (EMI, Principal, APR, Late Fee, Due Date)
               │  [Short-circuits CRITICAL & trivial acknowledgements]
               ▼
  Tier 2: Calibrated Semantic ML & Trajectory (100% Offline, Disjoint Template Families)
          ├─ Char(3-5) + Word(1-2) TF-IDF + Disjoint Platt Sigmoid Calibration
          └─ O(1)-Memory Monotonic Boiling-Frog Trajectory Scorer
               │  [Routes gray-zone [0.35, 0.75] & CRITICAL to Tier 3]
               ▼
  Tier 3: Escalation Router + TurnCoordinator (Idempotency/OOO) + SHA-256 Hash-Chained Ledger
```

## One-Command Execution (Zero Network Access)

Repository: `https://github.com/shauryamudgal/yubi-challenge-voice-safety`

### Local (`uv` + Python 3.12)
```bash
git clone https://github.com/shauryamudgal/yubi-challenge-voice-safety.git
cd yubi-challenge-voice-safety
make run
```

### Clean-Room Offline Container
```bash
docker build -t vigilvoice .
docker run --rm --network none -v "$(pwd)/artifacts:/app/artifacts" vigilvoice
```

Both commands run well under the 3-minute cutoff (`~47s` local `make run`, `~57s` offline Docker run), executing all 50 tests (including the 6 `hypothesis` formal invariants and 6-family adversarial red-team fuzzer), the Naive Baseline vs. VigilVoice 100,000-call diurnal benchmark + 10,000-call no-dedup stress test, 100,000-entry SHA-256 ledger verification, and generating:
- `artifacts/audit_report.html` (zero-CDN single-file interactive forensic dashboard)
- `artifacts/benchmark_results.json` (complete machine-readable telemetry)

## Measured Performance & Quality Summary

| Metric | Measured Result |
| --- | --- |
| Inline Single-Turn Streaming Latency (2,000 unbatched turns) | `p50=0.608 ms` \| `p95=0.835 ms` \| `p99=0.984 ms` |
| 100,000-Call Diurnal Production Batch (+SHA-256 Ledger) | `25.18s` (`3,970.7 calls/s`, `15,203.8 turns/s`) — **11.6x** vs. Naive Baseline |
| 10,000-Call High-Entropy Stress (0% Dedup) | `5.30s` (`1,886.5 calls/s`) — **14.9x** headroom over 10x 5x-peak burst |
| 100k Classification & Critical FNR | `Precision=1.0000` \| `Recall=1.0000` \| `F1=1.0000` \| **`Critical FNR=0.00%`** |
| Tier-2 Held-Out Disjoint Evaluation | `Macro-F1=1.0000` \| `Overall ECE=0.0090` |
| Tier-3 Escalation & LLM Cost Reduction | `5,352` critical + `4,449` uncertainty-band -> **`90.20%` cost reduction** |
| SHA-256 Ledger Verification | `100,000` entries verified in `2.21s` (`verified=True`) |
| 6-Family Adversarial Fuzzer | `72/72` (`100.0%` detection, `0.0%` FNR) |

## Six Formal Invariants (`tests/invariants/test_formal_invariants.py`)
1. **Zero False Negatives on Deterministic Hard Breaches** (calling hours, Luhn cards, Verhoeff Aadhaar, numeric hallucinations, post-DND turns).
2. **Monotonic Severity Dominance** (polite/benign suffix turns never lower `max_severity` or erase recorded violations).
3. **Strict FSM Lifecycle Soundness** (restricted actions prior to all 3 mandatory disclosures always emit `DISCLOSURE_ORDER_VIOLATION`).
4. **Concurrency, Replay & Out-of-Order Idempotency** (duplicate keys & permuted arrivals yield identical verdicts).
5. **Cryptographic Ledger Tamper-Evidence** (payload mutation, deletion, or swap raises `LedgerTamperError(corrupted_index=k)`).
6. **Bounded Per-Call Memory** (`__slots__` FSM/trajectory states remain $O(1)$ over 500-turn conversations and evict cleanly).

## Repository Layout & Additional Commands

```text
README.md                            # Architecture overview, benchmarks, and one-command run
SUBMISSION.md                        # Technical write-up conforming to Yubi template (<= 800 words)
Dockerfile                           # Multi-stage pinned Python 3.12 container (zero network runtime)
Makefile                             # make run | make test | make bench | make serve | make docker-run
pyproject.toml                       # Pinned Python 3.12 dependencies, pytest & ruff config
uv.lock                              # Exact deterministic dependency lockfile
policies/bfsi_voice_v1.yaml          # Declarative Policy-as-Code ruleset
src/voice_guard/domain/              # Pydantic v2 schemas, ordered Severity, exceptions
src/voice_guard/policy/              # YAML loader, strict schema validator, SHA-256 hasher
src/voice_guard/normalizer/          # NFKC, homoglyphs, leetspeak, EN/HI spoken-digit parser
src/voice_guard/fsm/                 # Tier 0 formal FSM & RBI/TRAI guardrails
src/voice_guard/detectors/           # Tier 1 (Aho-Corasick, Luhn, Verhoeff, Numeric) + Tier 2 ML
src/voice_guard/ledger/              # Tier 3 escalation router, idempotency, SHA-256 chain
src/voice_guard/engine/              # Cascading orchestrator (inline + vectorized 100k batch)
src/voice_guard/simulator/           # Diurnal 100k BFSI traffic generator
src/voice_guard/fuzzer/              # 6-family adversarial red-team fuzzer
src/voice_guard/benchmarks/          # Naive Baseline vs. Optimized Cascade benchmark harness
src/voice_guard/report/              # Zero-CDN single-file HTML forensic dashboard
src/voice_guard/api/                 # FastAPI real-time guardrail service
src/voice_guard/cli.py               # Unified CLI entrypoint (`run`, `serve`, `verify`)
tests/                               # unit/, invariants/, adversarial/, integration/
```

- `make test` — Run `uv lock --check`, `pytest -v`, and `ruff check src tests`
- `make bench` — Run only the benchmark harness
- `make serve` — Start FastAPI service (`GET /health`, `POST /v1/audit/turn`, `POST /v1/audit/call`, `GET /v1/ledger/verify`)
- `make verify` — Quick policy hash, sample audit, and ledger integrity check
