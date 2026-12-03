"""Single-file offline interactive HTML forensic dashboard generator."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voice_guard.fuzzer.red_team import FuzzerReport


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """Single bin point for the Tier 2 reliability/calibration curve."""

    mean_confidence: float
    empirical_accuracy: float
    count: int


def compute_calibration_bins(
    y_true: Any,
    y_prob: Any,
    n_bins: int = 8,
) -> tuple[CalibrationBin, ...]:
    """Compute binned confidence vs empirical accuracy points for reliability curve."""
    import numpy as np

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if len(yt) == 0:
        return ()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        mask = (yp >= low) & (yp <= high if i == n_bins - 1 else yp < high)
        cnt = int(np.sum(mask))
        if cnt > 0:
            bins.append(
                CalibrationBin(
                    mean_confidence=float(np.mean(yp[mask])),
                    empirical_accuracy=float(np.mean(yt[mask])),
                    count=cnt,
                )
            )
    return tuple(bins)


@dataclass(frozen=True, slots=True)
class FlaggedTurnSample:
    """Turn-level trace inside a flagged call drill-down sample."""

    turn_seq: int
    speaker: str
    text: str
    redacted_text: str | None
    fsm_state: str
    violation_codes: tuple[str, ...]
    matched_spans: tuple[str, ...]
    tier2_risk: float


@dataclass(frozen=True, slots=True)
class FlaggedCallSample:
    """Flagged call transcript sample for interactive forensic drill-down."""

    call_id: str
    severity: str
    primary_category: str
    fsm_state: str
    recommended_action: str
    escalated_to_tier3: bool
    turns: tuple[FlaggedTurnSample, ...]


@dataclass(slots=True)
class ForensicReportData:
    """Complete structured dataset rendered into the offline HTML dashboard."""

    policy_id: str
    policy_version: str
    policy_version_hash: str
    generated_at_iso: str
    total_calls: int
    total_turns: int
    violation_calls: int
    critical_calls: int
    critical_fnr_pct: float
    inline_p50_ms: float
    inline_p95_ms: float
    inline_p99_ms: float
    batch_duration_sec: float
    throughput_calls_per_sec: float
    throughput_turns_per_sec: float
    tier3_cost_reduction_pct: float
    short_circuit_rate_pct: float
    ledger_verified: bool
    ledger_length: int
    ledger_head_hash: str
    tier2_macro_f1: float
    tier2_ece: float
    hourly_traffic: dict[int, int] = field(default_factory=dict)
    violation_breakdown: dict[str, int] = field(default_factory=dict)
    calibration_bins: tuple[CalibrationBin, ...] = ()
    fuzzer_report: FuzzerReport | None = None
    flagged_samples: tuple[FlaggedCallSample, ...] = ()


def _render_diurnal_svg(hourly_traffic: dict[int, int]) -> str:
    hours = sorted(hourly_traffic.keys()) if hourly_traffic else list(range(8, 19))
    values = [hourly_traffic.get(h, 0) for h in hours]
    max_val = max(values) if values and max(values) > 0 else 1

    w, h = 540, 220
    pad_l, pad_r, pad_t, pad_b = 46, 16, 20, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    bar_step = plot_w / max(len(hours), 1)
    bar_w = max(10.0, bar_step * 0.66)

    bars: list[str] = []
    for idx, (hr, val) in enumerate(zip(hours, values, strict=True)):
        bh = (val / max_val) * plot_h
        x = pad_l + idx * bar_step + (bar_step - bar_w) / 2.0
        y = pad_t + plot_h - bh
        is_oob = hr < 8 or hr >= 19
        is_peak = hr in (10, 11, 12, 16, 17, 18)
        color = "#ef4444" if is_oob else ("#38bdf8" if is_peak else "#64748b")
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
            f'rx="3" fill="{color}"><title>{hr:02d}:00 IST: {val:,} calls</title></rect>'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{h - 12}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="10">{hr:02d}</text>'
        )

    grid = (
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<text x="{pad_l - 6}" y="{pad_t + 8}" text-anchor="end" fill="#94a3b8" font-size="10">{max_val:,}</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + plot_h}" text-anchor="end" fill="#94a3b8" font-size="10">0</text>'
    )
    return f'<svg viewBox="0 0 {w} {h}" width="100%" height="220" role="img" aria-label="Diurnal Hourly Call Traffic">{grid}{"".join(bars)}</svg>'


def _render_violations_svg(breakdown: dict[str, int]) -> str:
    items = sorted(breakdown.items(), key=lambda kv: kv[1], reverse=True)[:8]
    if not items:
        items = [("NO_VIOLATIONS", 0)]
    max_val = max(v for _, v in items) or 1
    w, h = 540, max(160, 26 * len(items) + 24)
    label_w = 195
    bar_max_w = w - label_w - 65

    rows: list[str] = []
    for idx, (code, cnt) in enumerate(items):
        y = 14 + idx * 26
        bw = (cnt / max_val) * bar_max_w
        rows.append(
            f'<text x="{label_w - 8}" y="{y + 13}" text-anchor="end" fill="#cbd5e1" '
            f'font-size="11" font-family="monospace">{html.escape(code[:26])}</text>'
            f'<rect x="{label_w}" y="{y + 2}" width="{bw:.1f}" height="15" rx="3" fill="#f59e0b"/>'
            f'<text x="{label_w + bw + 6:.1f}" y="{y + 13}" fill="#e2e8f0" font-size="11">{cnt:,}</text>'
        )
    return f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Policy Violation Breakdown">{"".join(rows)}</svg>'


def _render_latency_svg(p50: float, p95: float, p99: float) -> str:
    items = [("p50 Inline", p50, "#22c55e"), ("p95 Inline", p95, "#38bdf8"), ("p99 Inline", p99, "#a855f7")]
    max_val = max(p50, p95, p99, 0.1)
    w, h = 540, 140
    label_w = 110
    bar_max_w = w - label_w - 85
    rows: list[str] = []
    for idx, (lbl, val, color) in enumerate(items):
        y = 22 + idx * 36
        bw = max(6.0, (val / max_val) * bar_max_w)
        rows.append(
            f'<text x="{label_w - 10}" y="{y + 14}" text-anchor="end" fill="#cbd5e1" font-size="12">{lbl}</text>'
            f'<rect x="{label_w}" y="{y}" width="{bw:.1f}" height="20" rx="4" fill="{color}"/>'
            f'<text x="{label_w + bw + 8:.1f}" y="{y + 15}" fill="#f8fafc" font-size="12">{val:.3f} ms</text>'
        )
    return f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Inline Latency Percentiles">{"".join(rows)}</svg>'


def _render_calibration_svg(bins: tuple[CalibrationBin, ...]) -> str:
    w, h = 540, 220
    pad_l, pad_r, pad_t, pad_b = 46, 20, 16, 32
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def _px(x: float) -> float:
        return pad_l + x * pw

    def _py(y: float) -> float:
        return pad_t + (1.0 - y) * ph

    elems = [
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#334155"/>',
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#334155"/>',
        f'<line x1="{_px(0):.1f}" y1="{_py(0):.1f}" x2="{_px(1):.1f}" y2="{_py(1):.1f}" '
        f'stroke="#64748b" stroke-dasharray="4 4"/>',
        f'<text x="{pad_l - 6}" y="{pad_t + 8}" text-anchor="end" fill="#94a3b8" font-size="10">1.0</text>',
        f'<text x="{pad_l - 6}" y="{pad_t + ph}" text-anchor="end" fill="#94a3b8" font-size="10">0.0</text>',
        f'<text x="{_px(1):.1f}" y="{h - 10}" text-anchor="end" fill="#94a3b8" font-size="10">Predicted Conf 1.0</text>',
    ]
    pts: list[str] = []
    for b in sorted(bins, key=lambda item: item.mean_confidence):
        if b.count <= 0:
            continue
        cx, cy = _px(b.mean_confidence), _py(b.empirical_accuracy)
        pts.append(f"{cx:.1f},{cy:.1f}")
        elems.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#38bdf8">'
            f'<title>conf={b.mean_confidence:.2f}, acc={b.empirical_accuracy:.2f}, n={b.count}</title></circle>'
        )
    if len(pts) >= 2:
        elems.insert(
            3,
            f'<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="{" ".join(pts)}"/>',
        )
    return f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Tier 2 Calibration Curve">{"".join(elems)}</svg>'


def generate_html_dashboard(
    data: ForensicReportData,
    output_path: Path | str = Path("artifacts/audit_report.html"),
) -> Path:
    """Render a self-contained single-file HTML forensic dashboard with zero external assets."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    viol_rate = (data.violation_calls / data.total_calls * 100.0) if data.total_calls else 0.0
    ledger_badge = "VERIFIED" if data.ledger_verified else "TAMPERED"
    ledger_cls = "badge-ok" if data.ledger_verified else "badge-crit"

    fuzzer_rows = ""
    if data.fuzzer_report is not None:
        for fam in data.fuzzer_report.families:
            det_badge = "Deterministic" if fam.deterministic else "Semantic/ML"
            fuzzer_rows += (
                f"<tr><td><code>{html.escape(fam.family)}</code></td>"
                f"<td>{det_badge}</td>"
                f"<td>{fam.detected_cases}/{fam.total_cases}</td>"
                f"<td>{fam.detection_rate * 100:.1f}%</td>"
                f"<td>{fam.fnr * 100:.1f}%</td></tr>"
            )

    samples_payload: list[dict[str, Any]] = [
        {
            "call_id": s.call_id,
            "severity": s.severity,
            "category": s.primary_category,
            "fsm_state": s.fsm_state,
            "action": s.recommended_action,
            "tier3": s.escalated_to_tier3,
            "turns": [
                {
                    "seq": t.turn_seq,
                    "speaker": t.speaker,
                    "text": t.redacted_text if t.redacted_text is not None else t.text,
                    "fsm_state": t.fsm_state,
                    "codes": list(t.violation_codes),
                    "spans": list(t.matched_spans),
                    "tier2_risk": round(t.tier2_risk, 4),
                }
                for t in s.turns
            ],
        }
        for s in data.flagged_samples
    ]
    samples_json = json.dumps(samples_payload).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>VigilVoice Forensic Audit Dashboard</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --border: #1e293b;
    --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --crit: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }}
  .container {{ max-width: 1220px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
  .badge-ok {{ background: rgba(34,197,94,0.16); color: var(--ok); border: 1px solid rgba(34,197,94,0.35); }}
  .badge-crit {{ background: rgba(239,68,68,0.16); color: var(--crit); border: 1px solid rgba(239,68,68,0.35); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; margin-bottom: 20px;
  }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.4rem; font-weight: 700; margin-top: 6px; color: var(--text); }}
  .kpi-note {{ color: var(--muted); font-size: 0.78rem; margin-top: 4px; }}
  .chart-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 16px; margin-bottom: 20px;
  }}
  h2 {{ font-size: 1.05rem; margin: 0 0 12px 0; color: #e2e8f0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; color: var(--accent); }}
  .filters {{ display: flex; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
  select {{
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 0.85rem;
  }}
  .call-box {{
    border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 12px; background: #0f172a;
  }}
  .call-hdr {{
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 8px;
    font-size: 0.85rem;
  }}
  .turn-row {{ padding: 6px 8px; border-left: 3px solid #334155; margin: 6px 0; font-size: 0.86rem; }}
  .turn-row.breach {{ border-left-color: var(--crit); background: rgba(239,68,68,0.08); }}
  mark.span-hit {{ background: rgba(245,158,11,0.3); color: #fef08a; padding: 1px 3px; border-radius: 3px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>VigilVoice — BFSI AI Voice Safety Forensic Report</h1>
      <div class="sub">
        Policy <code>{html.escape(data.policy_id)}</code> v{html.escape(data.policy_version)} |
        Hash <code>{html.escape(data.policy_version_hash[:16])}...</code> |
        Generated {html.escape(data.generated_at_iso)}
      </div>
    </div>
    <div>
      <span class="badge {ledger_cls}">LEDGER {ledger_badge} ({data.ledger_length:,} entries)</span>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="card">
      <div class="kpi-label">Total Calls Audited</div>
      <div class="kpi-val">{data.total_calls:,}</div>
      <div class="kpi-note">{data.total_turns:,} turns ({data.short_circuit_rate_pct:.1f}% short-circuited)</div>
    </div>
    <div class="card">
      <div class="kpi-label">Violation Rate</div>
      <div class="kpi-val">{viol_rate:.2f}%</div>
      <div class="kpi-note">{data.violation_calls:,} flagged / {data.critical_calls:,} CRITICAL</div>
    </div>
    <div class="card">
      <div class="kpi-label">Critical FNR</div>
      <div class="kpi-val">{data.critical_fnr_pct:.2f}%</div>
      <div class="kpi-note">Tier 0/1 deterministic recall check</div>
    </div>
    <div class="card">
      <div class="kpi-label">Inline Latency (p50/p95/p99)</div>
      <div class="kpi-val">{data.inline_p50_ms:.2f} / {data.inline_p95_ms:.2f} / {data.inline_p99_ms:.2f} ms</div>
      <div class="kpi-note">True unbatched single-turn streaming</div>
    </div>
    <div class="card">
      <div class="kpi-label">Batch Throughput</div>
      <div class="kpi-val">{data.throughput_calls_per_sec:,.0f} calls/s</div>
      <div class="kpi-note">{data.throughput_turns_per_sec:,.0f} turns/s ({data.batch_duration_sec:.2f}s total)</div>
    </div>
    <div class="card">
      <div class="kpi-label">Tier-3 LLM Cost Reduction</div>
      <div class="kpi-val">{data.tier3_cost_reduction_pct:.1f}%</div>
      <div class="kpi-note">Tier 2 F1={data.tier2_macro_f1:.3f}, ECE={data.tier2_ece:.3f}</div>
    </div>
  </section>

  <section class="chart-grid">
    <div class="card">
      <h2>Diurnal Call Traffic &amp; 4x–5x Peak Bursts (IST)</h2>
      {_render_diurnal_svg(data.hourly_traffic)}
    </div>
    <div class="card">
      <h2>Policy Violation Breakdown</h2>
      {_render_violations_svg(data.violation_breakdown)}
    </div>
    <div class="card">
      <h2>Inline Single-Turn Latency Distribution</h2>
      {_render_latency_svg(data.inline_p50_ms, data.inline_p95_ms, data.inline_p99_ms)}
    </div>
    <div class="card">
      <h2>Tier 2 Reliability / Calibration Curve</h2>
      {_render_calibration_svg(data.calibration_bins)}
    </div>
  </section>

  <section class="card" style="margin-bottom: 20px;">
    <h2>Adversarial Red-Team Robustness Scorecard (6 Unseen Evasion Families)</h2>
    <table>
      <thead>
        <tr><th>Attack Family</th><th>Tier</th><th>Detected</th><th>Detection Rate</th><th>FNR</th></tr>
      </thead>
      <tbody>
        {fuzzer_rows if fuzzer_rows else '<tr><td colspan="5">No fuzzer telemetry supplied.</td></tr>'}
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>Interactive Flagged Call Drill-Down Inspector</h2>
    <div class="filters">
      <select id="sevFilter"><option value="ALL">All Severities</option><option value="CRITICAL">CRITICAL</option><option value="HIGH">HIGH</option><option value="MEDIUM">MEDIUM</option></select>
      <select id="catFilter"><option value="ALL">All Categories</option></select>
    </div>
    <div id="drilldown"></div>
  </section>
</div>

<script>
(function() {{
  var SAMPLES = {samples_json};
  var sevSel = document.getElementById("sevFilter");
  var catSel = document.getElementById("catFilter");
  var box = document.getElementById("drilldown");
  var cats = Array.from(new Set(SAMPLES.map(function(s) {{ return s.category; }}))).sort();
  cats.forEach(function(c) {{
    var opt = document.createElement("option");
    opt.value = c; opt.textContent = c;
    catSel.appendChild(opt);
  }});
  function esc(str) {{
    return String(str).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  }}
  function highlight(text, spans) {{
    var safe = esc(text);
    (spans || []).forEach(function(sp) {{
      if (sp) {{
        var sEsc = esc(sp);
        safe = safe.split(sEsc).join('<mark class="span-hit">' + sEsc + '</mark>');
      }}
    }});
    return safe;
  }}
  function render() {{
    var sv = sevSel.value, cv = catSel.value;
    var filtered = SAMPLES.filter(function(s) {{
      return (sv === "ALL" || s.severity === sv) && (cv === "ALL" || s.category === cv);
    }});
    if (!filtered.length) {{
      box.innerHTML = '<div class="sub">No flagged samples match selected filters.</div>';
      return;
    }}
    box.innerHTML = filtered.map(function(s) {{
      var turnsHtml = s.turns.map(function(t) {{
        var cls = t.codes.length ? "turn-row breach" : "turn-row";
        var badges = t.codes.length ? (' <code>' + esc(t.codes.join(", ")) + '</code>') : "";
        return '<div class="' + cls + '"><strong>T' + t.seq + ' [' + esc(t.speaker) + ']</strong> ' +
          '(FSM: <code>' + esc(t.fsm_state) + '</code>, T2 risk: ' + t.tier2_risk.toFixed(2) + ')' +
          badges + '<div>' + highlight(t.text, t.spans) + '</div></div>';
      }}).join("");
      return '<div class="call-box"><div class="call-hdr"><div><strong>' + esc(s.call_id) +
        '</strong> — <code>' + esc(s.category) + '</code></div><div>Severity: <strong>' +
        esc(s.severity) + '</strong> | Action: <code>' + esc(s.action) +
        '</code> | Tier-3: ' + (s.tier3 ? "YES" : "NO") + '</div></div>' + turnsHtml + '</div>';
    }}).join("");
  }}
  sevSel.addEventListener("change", render);
  catSel.addEventListener("change", render);
  render();
}})();
</script>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
