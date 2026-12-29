"""CLI entrypoint for Backtest Overfitting & PBO Auditor."""

from __future__ import annotations

import argparse
import os
from pbo_auditor.engine import run_full_audit
from pbo_auditor.lm_studio import query_lm_studio, DEFAULT_LM_STUDIO_URL, DEFAULT_MODEL
from pbo_auditor.report import render_html_report


def build_offline_memo(audit: dict) -> str:
    pbo = audit["cscv_pbo"]
    dsr = audit["deflated_sharpe"]
    return (
        f"[Deterministic Quant Governance Summary — Verdict: {audit['risk_grade']}]\n"
        f"1. CSCV PBO is {pbo['pbo']*100:.1f}% across {pbo['num_combinations']} symmetric train/test splits "
        f"(IS Sharpe {pbo['mean_is_best_sharpe']:.2f} -> OOS Sharpe {pbo['mean_oos_selected_sharpe']:.2f}).\n"
        f"2. Observed Sharpe ({dsr['observed_sharpe']:.2f}) vs expected null maximum across {pbo['num_strategies']} trials "
        f"({dsr['expected_max_null_sharpe']:.2f}) yields a Deflated Sharpe probability of {dsr['deflated_sharpe_prob']*100:.1f}%.\n"
        f"3. Recommendation: {'Reject or shrink trial space before paper trading.' if pbo['pbo'] >= 0.4 else 'Proceed to out-of-sample walk-forward paper trading with tight drawdown caps.'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest Overfitting & PBO Auditor")
    parser.add_argument("--strategies", type=int, default=16)
    parser.add_argument("--bars", type=int, default=400)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--lm-studio", action="store_true", help="Query local LM Studio for governance memo")
    parser.add_argument("--lm-studio-url", default=DEFAULT_LM_STUDIO_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out-html", default="docs/sample_report.html")
    args = parser.parse_args()

    audit = run_full_audit(n_strategies=args.strategies, t_bars=args.bars, num_blocks=args.blocks)
    fallback = build_offline_memo(audit)
    if args.lm_studio:
        ai_memo = query_lm_studio(
            system_prompt="You are a quantitative risk auditor specializing in Bailey-Lopez de Prado backtest overfitting diagnostics.",
            user_prompt=f"Audit these backtest validation stats and give 3 concrete deployment recommendations: {audit}",
            fallback_text=fallback,
            base_url=args.lm_studio_url,
            model=args.model,
        )
    else:
        ai_memo = {"mode": "offline_deterministic", "commentary": fallback}

    os.makedirs(os.path.dirname(args.out_html) or ".", exist_ok=True)
    with open(args.out_html, "w", encoding="utf-8") as f:
        f.write(render_html_report(audit, ai_memo))
    print(f"Audit complete: PBO={audit['cscv_pbo']['pbo']:.2%}, DSR={audit['deflated_sharpe']['deflated_sharpe_prob']:.2%}, HTML -> {args.out_html}")


if __name__ == "__main__":
    main()
