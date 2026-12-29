"""Warm editorial SVG HTML report generator for Backtest Overfitting PBO Auditor."""

from __future__ import annotations

from typing import Dict, Any

SHELL = '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="UTF-8" />\n<meta name="viewport" content="width=device-width, initial-scale=1.0" />\n<title>{title}</title>\n<style>\n  :root {{\n    --bg: #fbf7f0;\n    --card: #fffdf8;\n    --ink: #241f1a;\n    --muted: #6c6258;\n    --accent: #b85d2b;\n    --accent2: #2d6a4f;\n    --border: #e6dccf;\n  }}\n  * {{ box-sizing: border-box; }}\n  body {{\n    margin: 0; padding: 32px 18px;\n    background: var(--bg); color: var(--ink);\n    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Georgia, serif;\n    line-height: 1.6;\n  }}\n  .wrap {{ max-width: 980px; margin: 0 auto; }}\n  header {{\n    border-bottom: 2px solid var(--border);\n    padding-bottom: 18px; margin-bottom: 24px;\n  }}\n  .eyebrow {{\n    text-transform: uppercase; letter-spacing: 0.12em; font-size: 12px;\n    color: var(--accent); font-weight: 700;\n  }}\n  h1 {{ margin: 6px 0 8px; font-size: 30px; }}\n  .sub {{ color: var(--muted); margin: 0; font-size: 15px; }}\n  .kpis {{\n    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));\n    gap: 14px; margin: 22px 0;\n  }}\n  .kpi {{\n    background: var(--card); border: 1px solid var(--border);\n    border-radius: 12px; padding: 16px 18px;\n  }}\n  .kpi .lbl {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }}\n  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: var(--ink); }}\n  .kpi .note {{ font-size: 12px; color: var(--accent2); margin-top: 2px; }}\n  .card {{\n    background: var(--card); border: 1px solid var(--border);\n    border-radius: 14px; padding: 22px; margin-bottom: 20px;\n  }}\n  h2 {{ margin: 0 0 12px; font-size: 19px; color: var(--accent); }}\n  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}\n  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}\n  th {{ color: var(--muted); font-size: 12px; text-transform: uppercase; }}\n  .memo {{\n    white-space: pre-wrap; background: #f6efe4; padding: 16px;\n    border-left: 4px solid var(--accent); border-radius: 8px; font-size: 14px;\n  }}\n  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 28px; }}\n</style>\n</head>\n<body>\n<div class="wrap">\n  <header>\n    <div class="eyebrow">{eyebrow}</div>\n    <h1>{title}</h1>\n    <p class="sub">{subtitle}</p>\n  </header>\n  <section class="kpis">{kpi_html}</section>\n  {body_html}\n  <footer>Generated with zero-dependency Python · Kai Teng (TurkeyKai) Quantitative &amp; Actuarial Portfolio</footer>\n</div>\n</body>\n</html>\n'


def build_logit_histogram_svg(logits: list[float]) -> str:
    bins = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]
    counts = [0] * (len(bins) - 1)
    for x in logits:
        xc = max(-2.99, min(2.99, x))
        for i in range(len(bins) - 1):
            if bins[i] <= xc < bins[i + 1]:
                counts[i] += 1
                break
    max_c = max(counts) if counts else 1
    w, h = 860, 230
    pad_l, pad_b = 45, 36
    bar_w = (w - pad_l - 20) / len(counts)
    bars = []
    for i, c in enumerate(counts):
        bh = (c / max(1, max_c)) * (h - pad_b - 25)
        x = pad_l + i * bar_w + 6
        y = h - pad_b - bh
        color = "#c04b2d" if bins[i + 1] <= 0.0 else "#2d6a4f"
        lbl = f"{bins[i]:.1f}..{bins[i+1]:.1f}"
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w-12:.1f}" height="{bh:.1f}" rx="5" fill="{color}"/>')
        bars.append(f'<text x="{x+(bar_w-12)/2:.1f}" y="{y-6:.1f}" text-anchor="middle" font-size="11" fill="#241f1a">{c}</text>')
        bars.append(f'<text x="{x+(bar_w-12)/2:.1f}" y="{h-14}" text-anchor="middle" font-size="10" fill="#6c6258">{lbl}</text>')
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="background:#f9f4eb;border-radius:10px">'
        + "".join(bars)
        + f'<line x1="{pad_l}" y1="{h-pad_b}" x2="{w-15}" y2="{h-pad_b}" stroke="#cbbba7" stroke-width="1.5"/>'
        + "</svg>"
    )


def render_html_report(audit: Dict[str, Any], ai_memo: Dict[str, Any]) -> str:
    pbo = audit["cscv_pbo"]
    dsr = audit["deflated_sharpe"]
    boot = audit["block_bootstrap"]
    leak = audit["lookahead_check"]

    kpis = [
        ("PBO (Overfit Prob)", f"{pbo['pbo']*100:.1f}%", f"{pbo['num_combinations']} CSCV splits"),
        ("Observed vs Null SR", f"{dsr['observed_sharpe']:.2f} vs {dsr['expected_max_null_sharpe']:.2f}", f"N={pbo['num_strategies']} trials"),
        ("Deflated Sharpe Prob", f"{dsr['deflated_sharpe_prob']*100:.1f}%", f"z = {dsr['z_stat']:.2f}"),
        ("Block Bootstrap p-val", f"{boot['bootstrap_p_value']:.4f}", leak["verdict"]),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="lbl">{a}</div><div class="val">{b}</div><div class="note">{c}</div></div>'
        for a, b, c in kpis
    )
    svg = build_logit_histogram_svg(pbo["logits"])
    body = f"""
  <div class="card">
    <h2>CSCV Out-of-Sample Rank Logit Distribution (Red = Overfit &lambda; &lt; 0, Green = Persistent &lambda; &ge; 0)</h2>
    {svg}
  </div>
  <div class="card">
    <h2>Audit Diagnostics Summary — Verdict: {audit['risk_grade']}</h2>
    <table>
      <tr><th>Metric</th><th>Value</th><th>Interpretation</th></tr>
      <tr><td>In-Sample Best Sharpe</td><td>{pbo['mean_is_best_sharpe']:.3f}</td><td>Average Sharpe of IS-winning strategy across CSCV splits</td></tr>
      <tr><td>Out-of-Sample Selected Sharpe</td><td>{pbo['mean_oos_selected_sharpe']:.3f}</td><td>Realized OOS Sharpe of IS winner (degradation signals overfitting)</td></tr>
      <tr><td>OOS Negative Sharpe Rate</td><td>{pbo['prob_oos_negative_sharpe']*100:.1f}%</td><td>Fraction of test splits where IS winner lost money</td></tr>
      <tr><td>Look-Ahead Bias Check</td><td>{leak['contemporaneous_corr']:.3f} vs {leak['proper_next_bar_corr']:.3f}</td><td>{leak['verdict']}</td></tr>
    </table>
  </div>
  <div class="card">
    <h2>Local LM Studio Quant Governance Memo ({ai_memo['mode']})</h2>
    <div class="memo">{ai_memo['commentary']}</div>
  </div>
"""
    return SHELL.format(
        eyebrow="Quantitative Strategy Validation · CSCV + DSR + LM Studio",
        title="Backtest Overfitting & PBO Audit Report",
        subtitle="Detecting data-snooping, multiple-testing inflation, and look-ahead leakage before live capital deployment.",
        kpi_html=kpi_html,
        body_html=body,
    )
