"""Zero-dependency Backtest Overfitting Auditor:
- Combinatorial Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting (PBO)
- Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR)
- Stationary Block Bootstrap Alpha Significance Test
- Look-Ahead Bias & Data Leakage Detector
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Dict, List, Sequence, Tuple, Any


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Acklam rational approximation for standard normal inverse CDF."""
    p = max(1e-12, min(1.0 - 1e-12, p))
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    pl, ph = 0.02425, 1.0 - 0.02425
    if p < pl:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= ph:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def sample_moments(xs: Sequence[float]) -> Dict[str, float]:
    n = len(xs)
    if n < 3:
        raise ValueError("Need at least 3 observations")
    mu = sum(xs) / n
    diffs = [x - mu for x in xs]
    var = sum(d * d for d in diffs) / (n - 1)
    sd = math.sqrt(max(var, 1e-18))
    skew = (sum((d / sd) ** 3 for d in diffs) / n)
    kurt = (sum((d / sd) ** 4 for d in diffs) / n)
    return {"n": n, "mean": mu, "std": sd, "skew": skew, "kurtosis": kurt}


def sharpe_ratio(xs: Sequence[float], annualization: float = 252.0) -> float:
    m = sample_moments(xs)
    if m["std"] <= 1e-12:
        return 0.0
    return (m["mean"] / m["std"]) * math.sqrt(annualization)


def deflated_sharpe_ratio(
    returns: Sequence[float],
    num_trials: int,
    sharpe_trials_std: float = 0.45,
    annualization: float = 252.0,
) -> Dict[str, float]:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)."""
    m = sample_moments(returns)
    n = m["n"]
    sr_hat = (m["mean"] / m["std"]) * math.sqrt(annualization)
    sr_per_bar = m["mean"] / m["std"]
    euler_gamma = 0.5772156649015329
    if num_trials <= 1:
        sr_star_ann = 0.0
    else:
        z1 = norm_ppf(1.0 - 1.0 / num_trials)
        z2 = norm_ppf(1.0 - 1.0 / (num_trials * math.e))
        sr_star_ann = sharpe_trials_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    sr_star_bar = sr_star_ann / math.sqrt(annualization)
    denom_sq = max(1e-12, 1.0 - m["skew"] * sr_per_bar + ((m["kurtosis"] - 1.0) / 4.0) * (sr_per_bar ** 2))
    z_stat = (sr_per_bar - sr_star_bar) * math.sqrt(max(1, n - 1)) / math.sqrt(denom_sq)
    dsr = norm_cdf(z_stat)
    return {
        "observed_sharpe": round(sr_hat, 4),
        "expected_max_null_sharpe": round(sr_star_ann, 4),
        "deflated_sharpe_prob": round(dsr, 4),
        "z_stat": round(z_stat, 4),
        "skew": round(m["skew"], 4),
        "kurtosis": round(m["kurtosis"], 4),
    }


def compute_cscv_pbo(
    strategy_matrix: Sequence[Sequence[float]],
    num_blocks: int = 8,
    annualization: float = 252.0,
) -> Dict[str, Any]:
    """Combinatorial Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting.

    strategy_matrix: list of N strategies, each a list of T periodic returns.
    """
    n_strats = len(strategy_matrix)
    if n_strats < 2:
        raise ValueError("Need at least 2 candidate strategies")
    t_len = min(len(s) for s in strategy_matrix)
    if num_blocks % 2 != 0 or num_blocks < 4:
        raise ValueError("num_blocks must be an even integer >= 4")
    block_size = t_len // num_blocks
    if block_size < 5:
        raise ValueError("Return series too short for requested num_blocks")

    # Partition each strategy into S equal blocks
    blocks = []
    for s in strategy_matrix:
        blocks.append([list(s[k * block_size : (k + 1) * block_size]) for k in range(num_blocks)])

    half = num_blocks // 2
    all_idx = set(range(num_blocks))
    logits: List[float] = []
    oos_ranks: List[float] = []
    is_best_sharpes: List[float] = []
    oos_selected_sharpes: List[float] = []

    for train_idx in itertools.combinations(range(num_blocks), half):
        test_idx = tuple(sorted(all_idx - set(train_idx)))
        is_scores = []
        oos_scores = []
        for s_i in range(n_strats):
            tr = [x for b in train_idx for x in blocks[s_i][b]]
            te = [x for b in test_idx for x in blocks[s_i][b]]
            is_scores.append(sharpe_ratio(tr, annualization))
            oos_scores.append(sharpe_ratio(te, annualization))
        best_i = max(range(n_strats), key=lambda idx: is_scores[idx])
        best_oos = oos_scores[best_i]
        # Relative rank omega in (0, 1)
        rank = sum(1 for v in oos_scores if v <= best_oos) / float(n_strats + 1)
        rank = max(1e-4, min(1.0 - 1e-4, rank))
        logit = math.log(rank / (1.0 - rank))
        logits.append(logit)
        oos_ranks.append(rank)
        is_best_sharpes.append(is_scores[best_i])
        oos_selected_sharpes.append(best_oos)

    pbo = sum(1 for lg in logits if lg < 0.0) / float(len(logits))
    prob_oos_loss = sum(1 for sr in oos_selected_sharpes if sr <= 0.0) / float(len(oos_selected_sharpes))
    return {
        "num_strategies": n_strats,
        "num_blocks": num_blocks,
        "num_combinations": len(logits),
        "pbo": round(pbo, 4),
        "prob_oos_negative_sharpe": round(prob_oos_loss, 4),
        "mean_is_best_sharpe": round(sum(is_best_sharpes) / len(is_best_sharpes), 4),
        "mean_oos_selected_sharpe": round(sum(oos_selected_sharpes) / len(oos_selected_sharpes), 4),
        "mean_logit": round(sum(logits) / len(logits), 4),
        "logits": [round(x, 4) for x in logits],
    }


def stationary_block_bootstrap_pvalue(
    returns: Sequence[float],
    n_boot: int = 300,
    avg_block_len: int = 10,
    seed: int = 42,
) -> Dict[str, float]:
    """Politis-Romano stationary block bootstrap test for H0: mean return <= 0."""
    rng = random.Random(seed)
    n = len(returns)
    obs_mean = sum(returns) / n
    centered = [r - obs_mean for r in returns]
    p_restart = 1.0 / max(1, avg_block_len)

    exceed = 0
    boot_means = []
    for _ in range(n_boot):
        idx = rng.randrange(n)
        total = 0.0
        for _t in range(n):
            total += centered[idx]
            if rng.random() < p_restart:
                idx = rng.randrange(n)
            else:
                idx = (idx + 1) % n
        bm = total / n
        boot_means.append(bm)
        if bm >= obs_mean:
            exceed += 1
    p_val = (exceed + 1.0) / (n_boot + 1.0)
    return {
        "observed_mean_daily": round(obs_mean, 6),
        "bootstrap_p_value": round(p_val, 4),
        "n_boot": n_boot,
        "avg_block_len": avg_block_len,
    }


def detect_lookahead_bias(signals: Sequence[float], returns: Sequence[float]) -> Dict[str, Any]:
    """Compare contemporaneous corr(signal_t, ret_t) vs properly lagged corr(signal_t, ret_{t+1})."""
    n = min(len(signals), len(returns))
    if n < 10:
        raise ValueError("Need at least 10 bars for look-ahead bias check")

    def corr(xs: Sequence[float], ys: Sequence[float]) -> float:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
        return num / den if den > 1e-12 else 0.0

    same_bar = corr(signals[:n], returns[:n])
    lagged = corr(signals[: n - 1], returns[1:n])
    suspicious = (abs(same_bar) > 0.25) and (abs(same_bar) > 2.0 * abs(lagged) + 0.12)
    return {
        "contemporaneous_corr": round(same_bar, 4),
        "proper_next_bar_corr": round(lagged, 4),
        "lookahead_flag": suspicious,
        "verdict": "POTENTIAL_LOOKAHEAD_LEAKAGE" if suspicious else "CLEAN_CAUSAL_ALIGNMENT",
    }


def generate_synthetic_backtest_suite(
    n_strategies: int = 16,
    t_bars: int = 400,
    true_edge_idx: int = 0,
    seed: int = 2026,
) -> Tuple[List[List[float]], List[float], List[float]]:
    """Generate realistic multi-trial strategy returns + signals for audit demonstration."""
    rng = random.Random(seed)
    base_market = [rng.gauss(0.0002, 0.011) for _ in range(t_bars)]
    signals = [rng.gauss(0.0, 1.0) for _ in range(t_bars)]
    matrix: List[List[float]] = []
    for k in range(n_strategies):
        # Strategy 0 has slight genuine out-of-sample persistence; others are noise-mined!
        if k == true_edge_idx:
            rets = [0.00045 + 0.20 * base_market[t] + rng.gauss(0.0, 0.0085) for t in range(t_bars)]
        else:
            # First half lucky noise, second half reverts (classic overfit pattern)
            drift_h1 = rng.uniform(-0.0002, 0.0011)
            drift_h2 = rng.uniform(-0.0006, 0.0002)
            rets = [
                (drift_h1 if t < t_bars // 2 else drift_h2) + rng.gauss(0.0, 0.0105)
                for t in range(t_bars)
            ]
        matrix.append(rets)
    return matrix, signals, base_market


def run_full_audit(
    n_strategies: int = 16,
    t_bars: int = 400,
    num_blocks: int = 8,
    seed: int = 2026,
) -> Dict[str, Any]:
    matrix, signals, market = generate_synthetic_backtest_suite(n_strategies, t_bars, seed=seed)
    pbo_res = compute_cscv_pbo(matrix, num_blocks=num_blocks)
    best_idx = max(range(len(matrix)), key=lambda i: sharpe_ratio(matrix[i]))
    best_rets = matrix[best_idx]
    all_srs = [sharpe_ratio(s) for s in matrix]
    sr_std = sample_moments(all_srs)["std"]
    dsr_res = deflated_sharpe_ratio(best_rets, num_trials=n_strategies, sharpe_trials_std=max(sr_std, 0.25))
    boot_res = stationary_block_bootstrap_pvalue(best_rets, n_boot=250, avg_block_len=10, seed=seed)
    leak_res = detect_lookahead_bias(signals, best_rets)

    risk_grade = "HIGH_OVERFIT_RISK" if pbo_res["pbo"] >= 0.50 or dsr_res["deflated_sharpe_prob"] < 0.50 else (
        "MODERATE_CAUTION" if pbo_res["pbo"] >= 0.25 else "ROBUST_CANDIDATE"
    )
    return {
        "selected_strategy_index": best_idx,
        "risk_grade": risk_grade,
        "cscv_pbo": pbo_res,
        "deflated_sharpe": dsr_res,
        "block_bootstrap": boot_res,
        "lookahead_check": leak_res,
    }
