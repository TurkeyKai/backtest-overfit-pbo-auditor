import io
import json
import unittest
from unittest.mock import patch

from pbo_auditor.engine import (
    compute_cscv_pbo,
    deflated_sharpe_ratio,
    detect_lookahead_bias,
    run_full_audit,
    stationary_block_bootstrap_pvalue,
)
from pbo_auditor.lm_studio import query_lm_studio
from pbo_auditor.report import render_html_report


class TestPBOAuditor(unittest.TestCase):
    def test_cscv_pbo_bounds_and_combinations(self):
        audit = run_full_audit(n_strategies=10, t_bars=320, num_blocks=6, seed=7)
        self.assertEqual(audit["cscv_pbo"]["num_combinations"], 20)  # C(6,3)=20
        self.assertGreaterEqual(audit["cscv_pbo"]["pbo"], 0.0)
        self.assertLessEqual(audit["cscv_pbo"]["pbo"], 1.0)

    def test_deflated_sharpe_penalizes_more_trials(self):
        import random
        rng = random.Random(11)
        rets = [rng.gauss(0.0005, 0.010) for _ in range(250)]
        d_small = deflated_sharpe_ratio(rets, num_trials=2, sharpe_trials_std=0.6)
        d_large = deflated_sharpe_ratio(rets, num_trials=100, sharpe_trials_std=0.6)
        self.assertGreater(d_small["deflated_sharpe_prob"], d_large["deflated_sharpe_prob"])

    def test_block_bootstrap_detects_strong_positive_drift(self):
        strong = [0.004 + (0.001 if i % 2 == 0 else -0.001) for i in range(200)]
        res = stationary_block_bootstrap_pvalue(strong, n_boot=120, avg_block_len=8, seed=1)
        self.assertLess(res["bootstrap_p_value"], 0.05)

    def test_lookahead_detector_flags_leaky_signal(self):
        import random
        rng = random.Random(7)
        rets = [rng.gauss(0.0, 0.01) for _ in range(160)]
        leaky_sig = [r * 2.0 for r in rets]  # contemporaneous peek!
        res = detect_lookahead_bias(leaky_sig, rets)
        self.assertTrue(res["lookahead_flag"])
        self.assertEqual(res["verdict"], "POTENTIAL_LOOKAHEAD_LEAKAGE")

    def test_lookahead_detector_passes_causal_signal(self):
        rets = [0.01 if i % 2 == 0 else -0.01 for i in range(100)]
        causal = [rets[i + 1] if i + 1 < len(rets) else 0.0 for i in range(len(rets))]
        # Shift so signal_t predicts ret_{t+1} rather than ret_t
        res = detect_lookahead_bias(causal, rets)
        self.assertFalse(res["lookahead_flag"])

    def test_invalid_blocks_raises(self):
        with self.assertRaises(ValueError):
            compute_cscv_pbo([[0.01]*40, [0.02]*40], num_blocks=5)

    def test_lm_studio_live_mocked_http(self):
        fake = {"model": "qwen2.5-14b", "choices": [{"message": {"content": "Reject overfit parameter grid."}}]}
        class _Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass
        with patch("urllib.request.urlopen", return_value=_Resp(json.dumps(fake).encode("utf-8"))):
            res = query_lm_studio("sys", "usr", "fallback")
        self.assertEqual(res["mode"], "lm_studio_live")
        self.assertIn("Reject overfit", res["commentary"])

    def test_lm_studio_offline_fallback_and_html_report(self):
        with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")):
            res = query_lm_studio("sys", "usr", "Offline deterministic memo")
        self.assertEqual(res["mode"], "offline_deterministic_fallback")
        audit = run_full_audit(n_strategies=8, t_bars=240, num_blocks=6, seed=3)
        html = render_html_report(audit, res)
        self.assertIn("<svg", html)
        self.assertIn("Offline deterministic memo", html)


if __name__ == "__main__":
    unittest.main()
