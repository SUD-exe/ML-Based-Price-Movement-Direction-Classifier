
import numpy as np
import pandas as pd


def generate_synthetic_minute_data(n_minutes: int = 20000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic minute-level OHLCV data with volatility clustering."""
    rng = np.random.default_rng(seed)

    # Volatility clustering via a simple GARCH(1,1)-like recursion
    omega, alpha, beta = 1e-6, 0.08, 0.90
    var = np.zeros(n_minutes)
    var[0] = omega / (1 - alpha - beta)
    returns = np.zeros(n_minutes)
    returns[0] = rng.normal(0, np.sqrt(var[0]))

    for t in range(1, n_minutes):
        var[t] = omega + alpha * returns[t - 1] ** 2 + beta * var[t - 1]
        # tiny mean-reversion drift + noise, keeps price from wandering unrealistically
        drift = -0.05 * returns[t - 1]
        returns[t] = drift + rng.normal(0, np.sqrt(var[t]))

    price = 100 * np.exp(np.cumsum(returns))
    volume = rng.lognormal(mean=8, sigma=0.5, size=n_minutes)

    timestamps = pd.date_range("2024-01-01 09:30", periods=n_minutes, freq="min")

    df = pd.DataFrame({
        "timestamp": timestamps,
        "close": price,
        "volume": volume,
    })
    # Approximate OHLC from close + small intrabar noise
    noise = rng.normal(0, price * 0.0005, size=n_minutes)
    df["open"] = df["close"].shift(1).fillna(df["close"].iloc[0]) + noise
    df["high"] = df[["open", "close"]].max(axis=1) + np.abs(noise)
    df["low"] = df[["open", "close"]].min(axis=1) - np.abs(noise)

    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def load_real_data(symbol: str, period: str = "5d", interval: str = "1m") -> pd.DataFrame:
    """
    Load real data via yfinance. Requires internet access — will raise an ImportError
    or ConnectionError if yfinance isn't installed or the network is unavailable.
    """
    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError("Run `pip install yfinance` to use real data mode.") from e

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)
    df = df.reset_index().rename(columns={
        "Datetime": "timestamp", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume",
    })
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def load_data(symbol: str, use_real_data: bool = False) -> pd.DataFrame:
    if use_real_data and symbol.upper() != "SYNTHETIC":
        print(f"Fetching real data for {symbol} via yfinance...")
        return load_real_data(symbol)
    print("Generating synthetic minute-level data (offline mode)...")
    return generate_synthetic_minute_data()


if __name__ == "__main__":
    df = load_data("SYNTHETIC")
    print(df.head())
    print(f"\nGenerated {len(df)} rows")
