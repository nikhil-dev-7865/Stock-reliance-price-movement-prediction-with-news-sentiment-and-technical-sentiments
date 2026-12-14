# Reliance Stock Prediction Using Machine Learning

A multi-source machine learning system that predicts **Reliance Industries (NSE: RELIANCE)** stock price direction and expected returns by combining fundamental analysis, technical indicators, and news sentiment.

> **Disclaimer:** This is a research and academic project. It is not financial advice and should not be used for actual trading decisions.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Data Sources](#data-sources)
- [Features](#features)
- [Models and Validation](#models-and-validation)
- [Results Summary](#results-summary)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Testing](#testing)
- [Frontend Dashboard](#frontend-dashboard)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Overview

This system answers two questions about a stock:

| Prediction | Type | Example Output |
|---|---|---|
| **Direction** | Classification (UP / DOWN) | UP |
| **Expected Return** | Regression (%) | +2.5% |

It uses three independent data pipelines — financial statements, OHLCV price data, and financial news — merged into a single time-aligned feature set for ML training.

---

## Architecture

```
                    STOCK
                      |
       +--------------+--------------+
       |              |              |
       v              v              v
   Financial       OHLCV          News
   Statements       Data           Data
       |              |              |
       v              v              v
   Fundamental    Technical        NLP
    Features       Features     Sentiment
       |              |              |
       +--------------+--------------+
                      |
                      v
              Feature Engineering
              (40 aligned features)
                      |
                      v
               ML Prediction
                      |
          +-----------+-----------+
          |                       |
          v                       v
     Direction                 Return
     (UP / DOWN)             (+/- %)
```

---

## Data Sources

| Source | Purpose | Examples |
|---|---|---|
| **Financial Statements** | Company fundamentals | Revenue, EPS, Net Income, P/E Ratio |
| **OHLCV (Yahoo Finance)** | Price behaviour and momentum | Open, High, Low, Close, Volume |
| **Financial News (Google News + FinBERT)** | Market sentiment | Positive / Negative / Neutral scores |

- **Stock:** Reliance Industries (RELIANCE.NS)
- **Period:** April 2018 – November 2026 (~2,088 trading days)
- **News:** ~3,400+ headlines scored with FinBERT (transformer-based financial sentiment model)
- **Benchmarks:** Nifty 50 index, Brent Crude oil (lagged 1 day)

---

## Features

**40 features** across three categories:

### Technical Indicators (from OHLCV)
- SMA (20, 50), EMA (20)
- RSI (14-period)
- MACD, MACD Signal, MACD Histogram
- Bollinger Bands (upper, middle, lower, width)
- ATR %, High-Low range %, Volatility (20-day)
- Close vs SMA50, Relative Strength ratio vs SMA50
- Dropout gap (open vs previous close)

### Fundamental Features
- Revenue growth, EPS, P/E ratio
- Debt-to-equity, net income margin

### Sentiment Features (NLP)
- Daily aggregate sentiment (FinBERT)
- 1-day and 5-day sentiment moving averages
- Sentiment z-score (1-day)
- Topic-specific sentiment: Retail, Telecom/Jio, New Energy, Oil & Gas

### Market Context
- Nifty 50 daily return (lagged 1 day)
- Brent Crude daily return (lagged 1 day)

---

## Models and Validation

### Prediction Targets

| Target | Definition | Horizon |
|---|---|---|
| `Direction_1d` | Close[t+1] > Close[t] | Next trading day |
| `Trend_Up` | 20-day avg (10 days ahead) > today's close | ~2 weeks |

### Classifiers Compared
- Logistic Regression
- Random Forest
- AdaBoost
- Bagging Classifier
- LightGBM
- Calibrated Rule (threshold-based, Trend_Up only)

### Baselines
- **Always-UP:** predict UP every day
- **Simple Rule:** `dropout_gap > 0` (Trend_Up only)
- **Shuffled-label control:** model trained on randomized labels

### Validation Strategy
- **Walk-forward by year:** train on all years before the test year, test one year at a time (2020–2026)
- **10-row purge gap** between train and test to prevent leakage
- **Nested model selection:** algorithm chosen on earlier years only, evaluated on the next unseen year
- **Normalization:** MinMax scaling fitted on training data only (per fold and per target)

---

## Results Summary

### Direction Prediction (1-day)

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 51.7% | 0.513 |
| LightGBM | 51.1% | 0.516 |
| Always-UP baseline | 51.5% | — |
| Shuffled-label control | 49.1% | — |

> **Conclusion:** No model reliably beats the always-UP baseline for next-day direction. This is consistent with the efficient market hypothesis for short-term predictions.

### Trend Prediction (2-week)

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Calibrated Rule (best) | 83.4% | 0.924 |
| Random Forest | 82.7% | 0.906 |
| Logistic Regression | 81.9% | 0.905 |
| Simple Rule baseline | 84.1% | — |
| Always-UP baseline | 50.3% | — |

> **Conclusion:** The 2-week trend is more predictable, though a simple mechanical rule (dropout gap > 0) performs comparably, suggesting the signal is largely momentum-driven.

### Backtest (long-only, with NSE trading costs)
- Buy-and-hold benchmark: ~+98–100% over the test period
- No ML model beat buy-and-hold after costs
- Calibrated rule: +12.9% total return (positive but below benchmark)

### Confidence Intervals
- 95% moving-block bootstrap intervals reported for all accuracy figures
- Non-overlap robustness check for Trend_Up (all 10 start-day offsets)
- Paired comparisons with McNemar test

---

## Project Structure

```
reliance-sentiment-ml/
|
+-- src/                          # Core Python modules
|   +-- __init__.py
|   +-- config.py                 # Load YAML config
|   +-- fetch_prices.py           # Download OHLCV from Yahoo Finance
|   +-- fetch_news.py             # Fetch headlines from Google News
|   +-- sentiment_scorer.py       # FinBERT sentiment scoring
|   +-- align_market_time.py      # IST market-time alignment
|   +-- build_features.py         # Feature engineering pipeline
|   +-- normalize.py              # Train-only MinMax/Standard/Robust scaling
|   +-- train_model.py            # Walk-forward training + model registry
|   +-- backtest.py               # Long-only backtest with NSE costs
|   +-- regression.py             # Return prediction (1-day, 10-day)
|   +-- predict_next_day.py       # Live signal generation
|   +-- prediction_log.py         # Forward-test logging and scoring
|   +-- export_csv.py             # Export dataset to CSV
|   +-- intervals.py              # Block bootstrap confidence intervals
|   +-- rule_model.py             # Calibrated rule classifier
|   +-- serve.py                  # API server for frontend
|   +-- tune_models.py            # Hyperparameter tuning
|
+-- configs/
|   +-- config.yaml               # All parameters, paths, model settings
|
+-- data/
|   +-- raw/                      # Original downloaded data
|   +-- processed/                # Engineered features, predictions
|   +-- interim/                  # Intermediate processing files
|   +-- exports/                  # CSV exports for inspection
|
+-- models/                       # Trained model files (.joblib, .pkl)
|   +-- model_registry.json       # Model metadata and selection record
|
+-- notebooks/
|   +-- 01_reliance_eda.ipynb     # Exploratory data analysis
|   +-- 02_sentiment_correlation.ipynb  # Sentiment-price correlation
|
+-- frontend/
|   +-- index.html                # Web dashboard
|   +-- style.css                 # Dashboard styling
|   +-- app.js                    # Dashboard logic and charts
|
+-- app/
|   +-- reliance_dashboard.py     # Streamlit dashboard
|
+-- tests/                        # Unit and integration tests (257 tests)
|
+-- reports/                      # Model metrics, backtest results, audit logs
|
+-- logs/                         # Prediction log (forward-test record)
|
+-- requirements.txt              # Python dependencies
+-- pytest.ini                    # Test configuration
+-- README.md                     # This file
+-- FINAL_SUBMISSION_AUDIT.md     # Submission audit checklist
```

---

## Installation

### Prerequisites
- Python 3.10 or later
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/reliance-sentiment-ml.git
cd reliance-sentiment-ml

# Create a virtual environment
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Key Dependencies
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — ML models and evaluation
- `lightgbm` — gradient boosting
- `transformers`, `torch` — FinBERT sentiment scoring
- `yfinance` — Yahoo Finance price data
- `gnews` — Google News headlines
- `streamlit` — interactive dashboard
- `scipy` — statistical tests
- `pyarrow` — Parquet file I/O (optional but recommended)

---

## Usage

### 1. Build Features (requires internet for first run)

```bash
python -m src.build_features
```

Downloads prices (Yahoo Finance), fetches news (Google News), scores sentiment (FinBERT), and builds the feature dataset.

### 2. Train Models

```bash
python -m src.train_model
```

Runs walk-forward validation, selects the best model per target, trains final models, and saves them to `models/`.

### 3. Run Backtest

```bash
python -m src.backtest
```

Simulates long-only trading with NSE transaction costs.

### 4. Generate Prediction

```bash
python -m src.predict_next_day
```

Generates a prediction for the next trading day using the latest data.

To refresh data before predicting:

```bash
python -m src.predict_next_day --refresh
```

### 5. Launch Dashboards

**Web Dashboard (static):**

```bash
python -m src.serve
```

Then open `http://localhost:8000` in your browser.

**Streamlit Dashboard (interactive):**

```bash
streamlit run app/reliance_dashboard.py
```

### 6. Export Data

```bash
python -m src.export_csv
```

Exports the full dataset as CSV files in `data/exports/`.

---

## Testing

```bash
python -m pytest -q
```

**Result:** 257 passed, 1 skipped (FinBERT download test requires internet).

Test coverage includes:
- Feature engineering and target construction
- Normalization (train-only fitting, clipping)
- Walk-forward fold boundaries and purge gaps
- IST market-time alignment
- Price validation and OHLC sanity
- Backtest cost calculations
- Prediction logging and scoring
- Confidence interval computation
- Frontend-backend integration

---

## Frontend Dashboard

The web dashboard displays:
- **Overview** — latest prediction signal, model metadata
- **Technical Analysis** — price chart with indicators
- **Fundamental Analysis** — financial statement trends
- **News Sentiment** — sentiment timeline and topic breakdown
- **ML Predictions** — walk-forward results, signal history
- **Forward Test** — live prediction log and scoring

---

## Known Limitations

1. **Direction_1d is near random** — next-day prediction accuracy (~51%) does not meaningfully exceed the always-UP baseline (~51.5%). This aligns with efficient market theory for short horizons.

2. **Trend_Up is largely mechanical** — the calibrated rule's accuracy (83.4%) is comparable to a simple no-learning rule (84.1%), suggesting the 2-week trend is driven by momentum rather than learned patterns.

3. **No model beats buy-and-hold** — after realistic NSE trading costs, all strategies underperform a passive buy-and-hold approach.

4. **Data dependencies** — Yahoo Finance and Google News APIs may change or become unavailable. The system handles failures gracefully but requires internet access for data refresh.

5. **Single stock** — trained and tested only on Reliance Industries. Results may not generalize to other stocks.

6. **Sentiment source change** — news before 2023 comes from Times of India (fewer headlines); 2023 onward uses Google News (many more headlines). This affects sentiment feature density.

---

## License

This project is for academic and research purposes only. Not intended for commercial use or as investment advice.
