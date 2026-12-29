# Backtest Overfitting & PBO Auditor (`backtest-overfit-pbo-auditor`)

> **Zero-dependency Python validator** implementing **Combinatorial Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting (PBO)**, **Deflated Sharpe Ratio (DSR)**, **Stationary Block Bootstrap**, **Look-Ahead Bias Detection**, and optional **local LM Studio (`http://localhost:1234/v1`)** quant governance commentary.
>
> **零依赖量化回测过拟合审计工具**：完整实现 Bailey & López de Prado 的 **CSCV 过拟合概率（PBO）**、**通缩夏普比率（DSR）**、**平稳区块自助法检验**、**未来函数泄漏检测**，并支持连接本地 **LM Studio** 生成量化风控审计意见（离线自动降级为确定性规则报告）。

---

## Why This Project Exists / 为什么需要它？

Most beginner quant strategies look amazing in backtests simply because the researcher tried 20–100 parameter combinations and kept the luckiest one (**selection bias / data snooping**). Before risking real capital, professional quant teams run an overfitting stress test:

1. **CSCV Probability of Backtest Overfitting (PBO)**: Splits your return matrix into $S$ equal time blocks (e.g., $S=8 \Rightarrow \binom{8}{4}=70$ symmetric train/test splits). In each split, it picks the best in-sample strategy and checks whether it falls into the bottom half out-of-sample ($\lambda < 0$).
2. **Deflated Sharpe Ratio (DSR)**: Adjusts the winning strategy's Sharpe ratio for non-normal skewness/kurtosis and the number of trials $N$ tested.
3. **Stationary Block Bootstrap**: Tests whether daily alpha is statistically distinguishable from zero while preserving return autocorrelation.
4. **Look-Ahead Bias Check**: Compares contemporaneous correlation $\\text{corr}(s_t, r_t)$ against causal next-bar correlation $\\text{corr}(s_t, r_{t+1})$.

---

## Step-by-Step Beginner Walkthrough / 新手分步上手教程

### Step 1: Run the Offline Deterministic Audit (Zero Installs!)
```bash
PYTHONPATH=src python3 -m pbo_auditor.cli --strategies 16 --bars 400 --blocks 8 --out-html docs/sample_report.html
```
Open `docs/sample_report.html` in your browser to inspect the warm editorial SVG CSCV logit histogram and audit table.

### Step 2: Connect Your Local LM Studio Model (Optional / Private On-Device AI)
1. Open **LM Studio** on macOS/Windows, load any local model (e.g., Qwen 2.5 / Llama 3), and start the local server at `http://localhost:1234/v1`.
2. Run with `--lm-studio`:
```bash
PYTHONPATH=src python3 -m pbo_auditor.cli --lm-studio --lm-studio-url http://localhost:1234/v1 --model local-model
```
If LM Studio is closed, the CLI gracefully falls back to the deterministic governance summary without crashing.

### Step 3: Run Unit Tests
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Project Structure / 项目结构
- `src/pbo_auditor/engine.py` — Pure-Python CSCV PBO, DSR, Stationary Block Bootstrap & Look-Ahead Bias engine
- `src/pbo_auditor/lm_studio.py` — Zero-dependency `urllib.request` LM Studio client + offline fallback
- `src/pbo_auditor/report.py` — Warm editorial SVG HTML audit dashboard generator
- `src/pbo_auditor/cli.py` — Command-line runner
- `tests/test_pbo_auditor.py` — 8 unit tests (including mocked LM Studio HTTP & fallback)
- `docs/sample_report.html` — Pre-generated interactive HTML sample report
