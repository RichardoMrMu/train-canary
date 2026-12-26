"""Terminal and self-contained HTML renderers for CanaryReport."""

from __future__ import annotations

import html
import json
from pathlib import Path

from .checks import CanaryReport, Severity

_BADGE = {
    Severity.PASS: "[PASS]",
    Severity.WARN: "[WARN]",
    Severity.FAIL: "[FAIL]",
}


def format_terminal(report: CanaryReport) -> str:
    lines = [
        "=" * 76,
        f"train-canary :: {report.title}",
        "=" * 76,
    ]
    for f in report.findings:
        lines.append(f"{_BADGE[f.severity]} {f.check_id} | {f.name}")
        lines.append(f"       {f.summary}")
        if f.remediation:
            lines.append(f"       Fix: {f.remediation}")
    summary = report.to_dict()["summary"]
    verdict = (
        "HEALTHY (SAFE TO LAUNCH)" if report.ok else "BLOCKED (SILENT BUGS DETECTED)"
    )
    lines.append("-" * 76)
    lines.append(
        f"Verdict: {verdict}  |  PASS={summary['pass']}  WARN={summary['warn']}  FAIL={summary['fail']}"
    )
    lines.append("=" * 76)
    return "\n".join(lines)


def render_html(reports: list[CanaryReport]) -> str:
    sections: list[str] = []
    for rep in reports:
        s = rep.to_dict()["summary"]
        status_cls = "ok" if rep.ok else "fail"
        status_txt = "SAFE TO LAUNCH" if rep.ok else f"BLOCKED ({s['fail']} FAIL)"
        cards: list[str] = []
        for f in rep.findings:
            sev = f.severity.value.lower()
            details_block = (
                f"<pre>{html.escape(json.dumps(f.details, indent=2))}</pre>"
                if f.details
                else ""
            )
            fix_block = (
                f"<div class='fix'><strong>Fix:</strong> {html.escape(f.remediation)}</div>"
                if f.remediation
                else ""
            )
            cards.append(
                f"""
                <div class="card {sev}">
                  <div class="card-head">
                    <span class="pill {sev}">{html.escape(f.severity.value)}</span>
                    <span class="cid">{html.escape(f.check_id)}</span>
                    <span class="cname">{html.escape(f.name)}</span>
                  </div>
                  <p class="summary">{html.escape(f.summary)}</p>
                  {fix_block}
                  {details_block}
                </div>
                """
            )
        sections.append(
            f"""
            <section class="report">
              <div class="report-head">
                <h2>{html.escape(rep.title)}</h2>
                <span class="verdict {status_cls}">{status_txt}</span>
              </div>
              <div class="stats">
                <span>PASS: <strong>{s["pass"]}</strong></span>
                <span>WARN: <strong>{s["warn"]}</strong></span>
                <span>FAIL: <strong>{s["fail"]}</strong></span>
              </div>
              {"".join(cards)}
            </section>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>train-canary Preflight Report</title>
<style>
  :root {{
    --bg: #0b1020; --panel: #131a2e; --border: #24304d; --text: #e6edf7; --muted: #93a4c3;
    --pass: #22c55e; --warn: #f59e0b; --fail: #ef4444;
  }}
  body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); margin: 0; padding: 32px; line-height: 1.5; }}
  .wrap {{ max-width: 1020px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); margin: 0 0 28px; font-size: 14px; }}
  .report {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px 24px; margin-bottom: 24px; }}
  .report-head {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
  .report-head h2 {{ margin: 0; font-size: 18px; }}
  .verdict {{ padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
  .verdict.ok {{ background: rgba(34,197,94,0.16); color: var(--pass); border: 1px solid var(--pass); }}
  .verdict.fail {{ background: rgba(239,68,68,0.16); color: var(--fail); border: 1px solid var(--fail); }}
  .stats {{ display: flex; gap: 18px; color: var(--muted); font-size: 13px; margin: 8px 0 16px; }}
  .card {{ border: 1px solid var(--border); border-left-width: 4px; border-radius: 10px;
    padding: 12px 16px; margin-bottom: 12px; background: rgba(11,16,32,0.55); }}
  .card.pass {{ border-left-color: var(--pass); }}
  .card.warn {{ border-left-color: var(--warn); }}
  .card.fail {{ border-left-color: var(--fail); }}
  .card-head {{ display: flex; align-items: center; gap: 10px; font-weight: 600; }}
  .pill {{ font-size: 11px; padding: 2px 8px; border-radius: 6px; font-weight: 700; }}
  .pill.pass {{ background: rgba(34,197,94,0.2); color: var(--pass); }}
  .pill.warn {{ background: rgba(245,158,11,0.2); color: var(--warn); }}
  .pill.fail {{ background: rgba(239,68,68,0.2); color: var(--fail); }}
  .cid {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); }}
  .summary {{ margin: 8px 0 4px; font-size: 14px; }}
  .fix {{ font-size: 13px; color: #cbd5e1; margin-top: 6px; }}
  pre {{ background: #070b16; border: 1px solid var(--border); border-radius: 8px; padding: 10px;
    font-size: 12px; color: #93c5fd; overflow-x: auto; margin: 8px 0 0; }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>train-canary :: LLM Training Silent-Bug Preflight</h1>
    <p class="sub">Zero-GPU invariant verification for SFT / RL / DDP pipelines before burning cluster hours.</p>
    {"".join(sections)}
  </div>
</body>
</html>
"""


def write_html(reports: list[CanaryReport], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(reports), encoding="utf-8")
    return out
