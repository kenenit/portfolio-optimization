# Portfolio Optimization — Time Series Forecasting for GMF Investments

10 Academy Week 9 Challenge (01–07 Jul 2026).

Applies time series forecasting (ARIMA/SARIMA and LSTM) to TSLA, and combines the
forecast with historical data for BND and SPY to build and backtest an
MPT-optimized portfolio.

## Project Structure

```
portfolio-optimization/
├── .vscode/settings.json
├── .github/workflows/unittests.yml   # CI: runs pytest on every push/PR
├── .gitignore
├── requirements.txt
├── data/
│   ├── raw/           # Raw YFinance CSVs (gitignored, regenerate locally)
│   └── processed/     # Cleaned data, returns, saved figures
├── notebooks/
│   ├── 01_data_extraction_eda.ipynb        # Task 1
│   ├── 02_forecasting_models.ipynb         # Task 2
│   ├── 03_future_forecast.ipynb            # Task 3
│   ├── 04_portfolio_optimization.ipynb     # Task 4
│   └── 05_backtesting.ipynb                # Task 5
├── src/
│   ├── data_loader.py      # YFinance fetch + cleaning + returns
│   ├── stationarity.py     # ADF test utilities
│   └── risk_metrics.py     # VaR, Sharpe Ratio, volatility, drawdown
├── tests/                   # pytest unit tests for src/
└── scripts/                 # optional CLI entry points
```

## Setup

```bash
git clone <your-repo-url>
cd portfolio-optimization
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
jupyter notebook notebooks/01_data_extraction_eda.ipynb
```

Run each notebook in order (01 → 05). Each notebook imports shared logic from `src/`
so the code is not duplicated across notebooks.

## Running Tests

```bash
pytest tests/ -v
```

## Assets

| Asset | Ticker | Role |
|---|---|---|
| Tesla | TSLA | High-growth, high-risk stock (forecast target) |
| Vanguard Total Bond Market ETF | BND | Low-risk, stability |
| S&P 500 ETF | SPY | Moderate-risk, diversified market exposure |

Data period: 2015-01-01 to 2026-06-30, sourced from YFinance.

## Status

- [x] Task 1 — Data extraction, cleaning, EDA, stationarity, risk metrics
- [ ] Task 2 — ARIMA/SARIMA and LSTM forecasting models
- [ ] Task 3 — Future forecast with confidence intervals
- [ ] Task 4 — Portfolio optimization (Efficient Frontier)
- [ ] Task 5 — Strategy backtesting
