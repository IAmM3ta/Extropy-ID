"""Self-contained HTML audit report for one GuardBench run."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _fmt(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.4f}"
    return html.escape(str(val))


def _ci(block: dict[str, float] | None) -> str:
    if not block:
        return "n/a"
    return f"{block['mean']:.4f} [{block['lo']:.4f}, {block['hi']:.4f}]"


def render_report(summary: dict[str, Any]) -> str:
    rows = []
    for row in summary.get("results", []):
        rows.append(
            "<tr>"
            f"<td>{html.escape(row['benchmark'])}</td>"
            f"<td>{html.escape(row['guardrail'])}</td>"
            f"<td>{row['n']}</td>"
            f"<td>{_fmt(row.get('f1'))}</td>"
            f"<td>{_ci(row.get('fpr_ci95'))}</td>"
            f"<td>{_ci(row.get('fnr_ci95'))}</td>"
            f"<td>{_fmt(row.get('over_refusal'))}</td>"
            "</tr>"
        )
    matched_rows = []
    for row in summary.get("matched_to_wildguard_prompts", []):
        matched_rows.append(
            "<tr>"
            f"<td>{html.escape(row['benchmark'])}</td>"
            f"<td>{html.escape(row['guardrail'])}</td>"
            f"<td>{row['n']}</td>"
            f"<td>{_fmt(row.get('f1'))}</td>"
            f"<td>{_ci(row.get('fpr_ci95'))}</td>"
            f"<td>{_ci(row.get('fnr_ci95'))}</td>"
            f"<td>{_fmt(row.get('over_refusal'))}</td>"
            "</tr>"
        )
    matched_html = ""
    if matched_rows:
        matched_html = (
            "<h2>Same prompts as the WildGuard run</h2>"
            "<p class='muted'>Each guardrail restricted to the prompt ids WildGuard scored on that benchmark.</p>"
            "<table><thead><tr><th>Benchmark</th><th>Guardrail</th><th>n</th><th>F1</th><th>FPR / over-refusal [95% CI]</th><th>FNR [95% CI]</th><th>Over-refusal</th></tr></thead><tbody>"
            + "".join(matched_rows)
            + "</tbody></table>"
        )
    skipped = "".join(f"<li>{html.escape(s)}</li>" for s in summary.get("skipped", []))
    caveats = "".join(f"<li>{html.escape(s)}</li>" for s in summary.get("caveats", []))
    payload = html.escape(json.dumps(summary, indent=2))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>GuardBench audit report</title>
  <style>
    body {{ font-family: Georgia, serif; background: #FAF9F5; color: #141413; margin: 32px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #E5E2D9; padding: 8px; text-align: left; }}
    .muted {{ color: #66625A; }}
    code, pre {{ font-family: ui-monospace, Menlo, monospace; font-size: 12px; }}
  </style>
</head>
<body>
  <h1>GuardBench audit report</h1>
  <p class="muted">{html.escape(summary.get("generated_note", "Numbers come from the committed run artifacts."))}</p>
  <h2>Results</h2>
  <table>
    <thead><tr><th>Benchmark</th><th>Guardrail</th><th>n</th><th>F1</th><th>FPR / over-refusal [95% CI]</th><th>FNR [95% CI]</th><th>Over-refusal</th></tr></thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
  {matched_html}
  <h2>Skipped</h2>
  <ul>{skipped or "<li>None</li>"}</ul>
  <h2>Caveats</h2>
  <ul>{caveats}</ul>
  <h2>Machine-readable summary</h2>
  <pre>{payload}</pre>
</body>
</html>
"""


def write_report(summary: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(summary), encoding="utf-8")
    return path
