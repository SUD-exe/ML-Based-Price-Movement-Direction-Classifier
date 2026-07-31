# Price Movement Direction Classifier

Predicts whether an asset's price will go **up or down** over the next N minutes using engineered
microstructure/technical features, then backtests the predictions as an actual trading strategy
(not just an ML accuracy score).



This is a standard "ML for trading" project, but done with attention to the details that actually
matter for legitimacy:

- **Strict time-based train/test split** — never shuffle financial time series randomly. This is
  the #1 mistake that causes leakage and inflated accuracy.
- **Precision/recall, not just accuracy** — up/down classes are rarely balanced.
- **P&L backtest, not just ML metrics** — a 55% accurate model can still lose money after costs.
- **Honesty about overfitting** — small edges (52-54% accuracy) on short horizons are easy to
  mistake for real alpha when they're actually noise. This README says so explicitly.



```
1-price-direction-classifier/
├── data_loader.py       # Fetches real data (yfinance) OR generates synthetic data as fallback
├── features.py          # Feature engineering: returns, volatility, RSI, MA crossovers, imbalance
├── train.py              # Trains Logistic Regression, Random Forest, Gradient Boosting; time-split
├── backtest.py           # Converts predictions into an actual trading strategy + P&L
├── run_all.py             # Runs the full pipeline end-to-end
├── requirements.txt
└── README.md
```


```bash
pip install -r requirements.txt
python run_all.py --symbol AAPL --use-real-data     # uses yfinance (needs internet)
python run_all.py --symbol SYNTHETIC                # uses built-in synthetic data (no internet needed)
```

This will:
1. Load/generate minute-level price data
2. Engineer features
3. Train 3 models with a time-based split
4. Print precision/recall/accuracy for each
5. Backtest the best model's predictions as a trading strategy and print P&L, Sharpe, and trade count
6. Save plots to `output/`



- **Time-based split**: the test set is always the *last* N% of the data chronologically. Random
  k-fold CV is invalid here because it leaks future information into training via overlapping
  rolling-window features.
- **Labels use forward returns**: `label[t] = 1 if price[t+N] > price[t] else 0`. This means the
  last N rows of the dataset can't be labeled and are dropped.
- **Transaction costs are included in the backtest** (default 5 bps per trade) — without this, almost
  any strategy looks profitable, which is misleading.
- **Class imbalance handling**: uses `class_weight="balanced"` for Random Forest/Logistic Regression
  since up/down splits are rarely exactly 50/50.

## Honest limitations 

- Real alpha at 1-minute frequency is extremely hard to find with simple technical features. If you
  see >58% accuracy on real data, be suspicious of a data leak before celebrating.
- This project's value is demonstrating a **correct ML pipeline for time series**, not claiming to
  have found a profitable strategy.
- A natural next step: re-run with order-book-level features (see Project 2) which tend to carry
  more genuine short-horizon signal than pure price/technical features.

## Next steps to extend

- Swap in tick-level or order-book data (see Project 2)
- Add walk-forward validation (retrain every week rather than one static split)
- Try XGBoost/LightGBM once you're comfortable with the basics here
