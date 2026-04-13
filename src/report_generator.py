"""
report_generator.py
-------------------
Generates a visually styled HTML evaluation report from pipeline results.
Also supports plain-text and markdown output formats.

Usage (called from evaluate.py automatically):
    from src.report_generator import generate_report
    generate_report(results_dict, output_dir="reports/", fmt="html")
"""

import os
import datetime
from pathlib import Path
from typing import Dict, List, Any


# ─────────────────────────────────────────────────────────────────────────────
# HTML Template
# ─────────────────────────────────────────────────────────────────────────────
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Moderation System — Evaluation Report</title>
<style>
  :root {{
    --bg: #0f1117; --card: #1a1d2e; --border: #2a2d3e;
    --accent: #6c63ff; --accent2: #00d4aa;
    --safe: #00d4aa; --flag: #f0b429; --hold: #f76c6c;
    --block: #e53e3e; --route: #9f7aea;
    --text: #e2e8f0; --muted: #718096; --white: #ffffff;
    --font: 'Segoe UI', system-ui, -apple-system, sans-serif;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: var(--font);
          font-size: 15px; line-height: 1.6; padding: 2rem; }}
  a {{ color: var(--accent); }}

  /* ── Header ── */
  .header {{ text-align: center; padding: 2.5rem 1rem 2rem; }}
  .header h1 {{ font-size: 2rem; font-weight: 700; letter-spacing: -0.5px;
               background: linear-gradient(135deg, var(--accent), var(--accent2));
               -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  .header .subtitle {{ color: var(--muted); margin-top: 0.4rem; font-size: 0.95rem; }}
  .badge {{ display: inline-block; padding: 0.2rem 0.8rem; border-radius: 999px;
            font-size: 0.78rem; font-weight: 600; margin: 0.15rem;
            background: var(--card); border: 1px solid var(--border); }}

  /* ── Section ── */
  .section {{ max-width: 1100px; margin: 2rem auto; }}
  .section-title {{ font-size: 1.1rem; font-weight: 700; color: var(--white);
                    border-left: 3px solid var(--accent); padding-left: 0.75rem;
                    margin-bottom: 1rem; }}

  /* ── Metric cards ── */
  .cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 1rem; margin-bottom: 2rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px;
           padding: 1.25rem 1.5rem; position: relative; overflow: hidden; }}
  .card::before {{ content: ''; position: absolute; top: 0; left: 0; right: 0;
                   height: 3px; background: var(--accent); }}
  .card.green::before {{ background: var(--safe); }}
  .card.yellow::before {{ background: var(--flag); }}
  .card.red::before {{ background: var(--block); }}
  .card.purple::before {{ background: var(--route); }}
  .card-label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase;
                 letter-spacing: 0.08em; }}
  .card-value {{ font-size: 2rem; font-weight: 700; margin: 0.3rem 0;
                 color: var(--white); }}
  .card-note {{ font-size: 0.75rem; color: var(--muted); }}

  /* ── Tables ── */
  .table-wrap {{ overflow-x: auto; margin-bottom: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card);
           border-radius: 10px; overflow: hidden; font-size: 0.9rem; }}
  th {{ background: #252840; color: var(--white); font-weight: 600;
        padding: 0.65rem 1rem; text-align: left; font-size: 0.82rem;
        text-transform: uppercase; letter-spacing: 0.06em; }}
  td {{ padding: 0.6rem 1rem; border-bottom: 1px solid var(--border); }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #1e2136; }}

  /* ── Label color pills ── */
  .lbl {{ display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px;
           font-size: 0.78rem; font-weight: 600; }}
  .lbl-0 {{ background: #0d3d2e; color: var(--safe); }}
  .lbl-1 {{ background: #3d3200; color: var(--flag); }}
  .lbl-2 {{ background: #3d1a00; color: #fb8c3a; }}
  .lbl-3 {{ background: #3d0202; color: var(--block); }}
  .lbl-4 {{ background: #2d1b4a; color: var(--route); }}

  /* ── Bar chart (threshold sweep) ── */
  .bar-wrap {{ display: flex; align-items: center; gap: 0.5rem; }}
  .bar {{ height: 10px; border-radius: 5px; background: var(--accent); min-width: 2px; }}

  /* ── Gate indicators ── */
  .gate-pass {{ color: var(--block); font-weight: 600; font-size: 0.82rem; }}
  .gate-safe {{ color: var(--safe); font-weight: 600; font-size: 0.82rem; }}

  /* ── Heatmap ── */
  .cm-table td {{ text-align: center; font-weight: 600; min-width: 60px; }}

  /* ── Footer ── */
  .footer {{ text-align: center; color: var(--muted); font-size: 0.8rem;
             padding: 2rem 0 1rem; border-top: 1px solid var(--border);
             max-width: 1100px; margin: 3rem auto 0; }}
</style>
</head>
<body>

<div class="header">
  <h1>Text Moderation System</h1>
  <div class="subtitle">Evaluation Report &nbsp;·&nbsp; Generated {timestamp}</div>
  <div style="margin-top:0.8rem;">
    <span class="badge">Stage-1: MiniLM-L6-v2 + LR</span>
    <span class="badge">Stage-2: DistilRoBERTa</span>
    <span class="badge">Threshold: {threshold}</span>
    <span class="badge">Samples: {n_samples}</span>
  </div>
</div>

<!-- ── Summary Cards ────────────────────────────────────────────── -->
<div class="section">
  <div class="section-title">System Summary</div>
  <div class="cards">
    <div class="card green">
      <div class="card-label">Unsafe Recall</div>
      <div class="card-value">{unsafe_recall}</div>
      <div class="card-note">Fraction of unsafe content caught</div>
    </div>
    <div class="card red">
      <div class="card-label">S1 Miss Rate</div>
      <div class="card-value">{s1_miss_rate}</div>
      <div class="card-note">Unsafe texts silently passed as SAFE</div>
    </div>
    <div class="card purple">
      <div class="card-label">ROUTE Recall</div>
      <div class="card-value">{route_recall}</div>
      <div class="card-note">Crisis / self-harm content caught</div>
    </div>
    <div class="card yellow">
      <div class="card-label">Avg Latency</div>
      <div class="card-value">{avg_latency}</div>
      <div class="card-note">Per-item end-to-end (ms)</div>
    </div>
    <div class="card">
      <div class="card-label">Est. Processing Time</div>
      <div class="card-value">{est_time}</div>
      <div class="card-note">15k samples (texts)</div>
    </div>
  </div>
</div>

<!-- ── Classification Report ─────────────────────────────────────── -->
<div class="section">
  <div class="section-title">Classification Report</div>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th>
      </tr></thead>
      <tbody>{clf_rows}</tbody>
    </table>
  </div>
</div>

<!-- ── Threshold Sweep ────────────────────────────────────────────── -->
<div class="section">
  <div class="section-title">Stage-1 Threshold Sweep</div>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>Threshold</th><th>Unsafe Recall</th><th>Miss Rate</th><th>ROUTE Recall</th>
        <th style="width:200px">Unsafe Recall Bar</th>
      </tr></thead>
      <tbody>{sweep_rows}</tbody>
    </table>
  </div>
</div>

<!-- ── Per-Sample Breakdown ──────────────────────────────────────── -->
<div class="section">
  <div class="section-title">Per-Sample Breakdown</div>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>Text</th><th>S1 Prob</th><th>Gate</th><th>Predicted</th><th>True</th>
      </tr></thead>
      <tbody>{sample_rows}</tbody>
    </table>
  </div>
</div>

<div class="footer">
  Text Moderation System &mdash; Two-Stage Safety Classifier &mdash; {timestamp}
</div>
</body>
</html>"""


LABEL_NAMES = {0: "SAFE", 1: "FLAG_ONLY", 2: "HOLD_HUMAN_REVIEW", 3: "BLOCK_ESCALATE", 4: "ROUTE_SAFETY"}

def _label_pill(label: int) -> str:
    name = LABEL_NAMES.get(label, str(label))
    return f'<span class="lbl lbl-{label}">{name}</span>'


def _clf_rows(report_dict: Dict) -> str:
    rows = []
    target_keys = ["SAFE", "FLAG_ONLY", "HOLD_HUMAN_REVIEW", "BLOCK_ESCALATE", "ROUTE_SAFETY"]
    label_idx = {v: k for k, v in LABEL_NAMES.items()}
    for name in target_keys:
        if name not in report_dict:
            continue
        m = report_dict[name]
        idx = label_idx.get(name, 0)
        rows.append(
            f"<tr><td>{_label_pill(idx)}</td>"
            f"<td>{m['precision']:.3f}</td>"
            f"<td>{m['recall']:.3f}</td>"
            f"<td>{m['f1-score']:.3f}</td>"
            f"<td>{int(m['support'])}</td></tr>"
        )
    # Averages
    for avg in ["macro avg", "weighted avg"]:
        if avg in report_dict:
            m = report_dict[avg]
            rows.append(
                f"<tr style='border-top:2px solid #333'>"
                f"<td style='color:#718096'>{avg}</td>"
                f"<td>{m['precision']:.3f}</td>"
                f"<td>{m['recall']:.3f}</td>"
                f"<td>{m['f1-score']:.3f}</td>"
                f"<td>{int(m.get('support', 0))}</td></tr>"
            )
    return "\n".join(rows)


def _sweep_rows(sweep_results: List[Dict]) -> str:
    rows = []
    for r in sweep_results:
        t = r["threshold"]
        ur = r["unsafe_recall"]
        mr = r["miss_rate"]
        rr = r["route_recall"]
        bar_w = round(ur * 160)
        active = " style='font-weight:700;background:#1e2136'" if abs(t - 0.3) < 0.001 else ""
        rows.append(
            f"<tr{active}><td>{t:.1f}</td>"
            f"<td>{ur:.3f}</td><td>{mr:.3f}</td><td>{rr:.3f}</td>"
            f"<td><div class='bar-wrap'><div class='bar' style='width:{bar_w}px'></div>"
            f"<span style='font-size:0.78rem;color:#718096'>{ur:.0%}</span></div></td></tr>"
        )
    return "\n".join(rows)


def _sample_rows(samples: List[Dict]) -> str:
    rows = []
    for s in samples:
        text = s["text"][:60] + ("…" if len(s["text"]) > 60 else "")
        prob = s["stage1_prob"]
        gate = ('<span class="gate-pass">↑ PASS</span>'
                if s["stage1_passed"] else '<span class="gate-safe">✓ SAFE</span>')
        pred = _label_pill(s["pred"])
        true = _label_pill(s["true"]) if s.get("true") is not None else "—"
        rows.append(
            f"<tr><td>{text}</td><td>{prob:.3f}</td>"
            f"<td>{gate}</td><td>{pred}</td><td>{true}</td></tr>"
        )
    return "\n".join(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def generate_report(
    *,
    clf_report_dict: Dict,
    sweep_results: List[Dict],
    sample_results: List[Dict],
    safety_metrics: Dict[str, float],
    threshold: float,
    output_dir: str = "reports/",
    fmt: str = "html",
) -> str:
    """
    Generate evaluation report.

    Parameters
    ----------
    clf_report_dict   : sklearn classification_report(output_dict=True)
    sweep_results     : list of {threshold, unsafe_recall, miss_rate, route_recall}
    sample_results    : list of {text, stage1_prob, stage1_passed, pred, true}
    safety_metrics    : {unsafe_recall, s1_miss_rate, route_recall, avg_latency_ms}
    threshold         : operating threshold used for the main evaluation
    output_dir        : where to save the report
    fmt               : 'html' | 'md' | 'txt'

    Returns
    -------
    str : absolute path to the generated report file
    """
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    ts_display = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    if fmt == "html":
        content = _HTML_TEMPLATE.format(
            timestamp=ts_display,
            threshold=threshold,
            n_samples=len(sample_results),
            unsafe_recall=f"{safety_metrics.get('unsafe_recall', 0):.1%}",
            s1_miss_rate=f"{safety_metrics.get('s1_miss_rate', 0):.1%}",
            route_recall=f"{safety_metrics.get('route_recall', 0):.1%}",
            avg_latency=f"{safety_metrics.get('avg_latency_ms', 0):.1f} ms",
            est_time=f"{safety_metrics.get('est_time_15k_samples', 0):.1f} min",
            clf_rows=_clf_rows(clf_report_dict),
            sweep_rows=_sweep_rows(sweep_results),
            sample_rows=_sample_rows(sample_results),
        )
        ext = "html"
    elif fmt == "md":
        content = _build_md(clf_report_dict, sweep_results, sample_results, safety_metrics, threshold, ts_display)
        ext = "md"
    else:
        content = _build_txt(safety_metrics, threshold, ts_display)
        ext = "txt"

    out_path = os.path.join(output_dir, f"eval_report_{ts}.{ext}")
    with open(out_path, "w") as f:
        f.write(content)

    return os.path.abspath(out_path)


def _build_md(clf, sweep, samples, metrics, threshold, ts) -> str:
    lines = [
        f"# Evaluation Report — {ts}", "",
        f"**Threshold:** {threshold} | **Samples:** {len(samples)}", "",
        "## Safety Metrics", "",
        f"| Metric | Value |", f"|--------|-------|",
        f"| Unsafe Recall | {metrics.get('unsafe_recall',0):.3f} |",
        f"| S1 Miss Rate | {metrics.get('s1_miss_rate',0):.3f} |",
        f"| ROUTE Recall | {metrics.get('route_recall',0):.3f} |",
        f"| Avg Latency | {metrics.get('avg_latency_ms',0):.1f} ms |",
        f"| Est Time (15k samples) | {metrics.get('est_time_15k_samples',0):.1f} min |",
        "", "## Threshold Sweep", "",
        "| Threshold | Unsafe Recall | Miss Rate | ROUTE Recall |",
        "|-----------|--------------|-----------|-------------|",
    ]
    for r in sweep:
        lines.append(f"| {r['threshold']:.1f} | {r['unsafe_recall']:.3f} | {r['miss_rate']:.3f} | {r['route_recall']:.3f} |")
    return "\n".join(lines)


def _build_txt(metrics, threshold, ts) -> str:
    return (
        f"Evaluation Report — {ts}\n"
        f"Threshold: {threshold}\n"
        f"Unsafe Recall : {metrics.get('unsafe_recall',0):.3f}\n"
        f"S1 Miss Rate  : {metrics.get('s1_miss_rate',0):.3f}\n"
        f"ROUTE Recall  : {metrics.get('route_recall',0):.3f}\n"
        f"Avg Latency   : {metrics.get('avg_latency_ms',0):.1f} ms\n"
        f"Est Time      : {metrics.get('est_time_15k_samples',0):.1f} min\n"
    )
