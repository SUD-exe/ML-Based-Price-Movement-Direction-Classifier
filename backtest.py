
import numpy as np
import pandas as pd


def backtest_strategy(test_df: pd.DataFrame, predictions: np.ndarray,
                       forward_horizon: int = 5, cost_bps: float = 5.0) -> dict:
   t_bps: round-trip transaction cost in basis points (default 5 bps = 0.05%)
    
    df = test_df.copy().reset_index(drop=True)
    df["prediction"] = predictions

    # Position: +1 if predicting up, -1 if predicting down (long/short strategy)
    df["position"] = np.where(df["prediction"] == 1, 1, -1)

    # Actual forward return over the holding period
    df["forward_return"] = (df["future_close"] - df["close"]) / df["close"]

    # Strategy return = position * forward return, minus transaction costs
    cost = cost_bps / 10000
    df["strategy_return"] = df["position"] * df["forward_return"] - cost

    df["cum_return"] = (1 + df["strategy_return"]).cumprod()

    total_return = df["cum_return"].iloc[-1] - 1
    n_trades = len(df)
    win_rate = (df["strategy_return"] > 0).mean()

    # Annualized Sharpe assuming ~390 minutes/trading day, 252 trading days/year
    periods_per_year = 390 * 252 / forward_horizon
    sharpe = (
        df["strategy_return"].mean() / df["strategy_return"].std() * np.sqrt(periods_per_year)
        if df["strategy_return"].std() > 0 else 0.0
    )

    running_max = df["cum_return"].cummax()
    drawdown = (df["cum_return"] - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "total_return_pct": total_return * 100,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "sharpe_annualized": sharpe,
        "max_drawdown_pct": max_drawdown * 100,
        "equity_curve": df["cum_return"],
        "df": df,
    }


def print_backtest_results(results: dict, cost_bps: float):
    print("\n" + "=" * 60)
    print(f"BACKTEST RESULTS (transaction cost: {cost_bps} bps round-trip)")
    print("=" * 60)
    print(f"  Total return:      {results['total_return_pct']:.2f}%")
    print(f"  Number of trades:  {results['n_trades']}")
    print(f"  Win rate:          {results['win_rate']:.2%}")
    print(f"  Annualized Sharpe: {results['sharpe_annualized']:.2f}")
    print(f"  Max drawdown:      {results['max_drawdown_pct']:.2f}%")
    print("\nReminder: compare this against a buy-and-hold baseline and a zero-cost")
    print("version before drawing conclusions. Also try cost_bps=0 vs cost_bps=10 to")
    print("see how sensitive the 'edge' is to transaction costs — this sensitivity is")
    print("itself an important finding to report.")
