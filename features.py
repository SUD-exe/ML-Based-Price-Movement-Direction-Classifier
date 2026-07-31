
import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def build_features(df: pd.DataFrame, forward_horizon: int = 5) -> pd.DataFrame:
    """
    df must have columns: timestamp, open, high, low, close, volume
    forward_horizon: how many minutes ahead the label looks
    """
    out = df.copy().sort_values("timestamp").reset_index(drop=True)

    # --- Returns over multiple lookback windows ---
    for w in [1, 5, 10, 20]:
        out[f"ret_{w}"] = out["close"].pct_change(w)

    # --- Rolling volatility ---
    out["ret_1"] = out["close"].pct_change(1)
    for w in [5, 15, 30]:
        out[f"vol_{w}"] = out["ret_1"].rolling(w).std()

    # --- Volume features ---
    out["vol_zscore_20"] = (
        (out["volume"] - out["volume"].rolling(20).mean()) / out["volume"].rolling(20).std()
    )

    # --- Moving average crossover signal ---
    out["ma_fast"] = out["close"].rolling(5).mean()
    out["ma_slow"] = out["close"].rolling(20).mean()
    out["ma_crossover"] = (out["ma_fast"] - out["ma_slow"]) / out["ma_slow"]

    # --- RSI ---
    out["rsi_14"] = compute_rsi(out["close"], 14)

    # --- VWAP deviation (approx, using rolling window as proxy for session VWAP) ---
    typical_price = (out["high"] + out["low"] + out["close"]) / 3
    rolling_vwap = (typical_price * out["volume"]).rolling(30).sum() / out["volume"].rolling(30).sum()
    out["vwap_dev"] = (out["close"] - rolling_vwap) / rolling_vwap

    # --- High-low range (intrabar volatility proxy) ---
    out["hl_range"] = (out["high"] - out["low"]) / out["close"]

    # --- Label: forward direction ---
    out["future_close"] = out["close"].shift(-forward_horizon)
    out["label"] = (out["future_close"] > out["close"]).astype(int)

    feature_cols = [
        "ret_1", "ret_5", "ret_10", "ret_20",
        "vol_5", "vol_15", "vol_30",
        "vol_zscore_20", "ma_crossover", "rsi_14", "vwap_dev", "hl_range",
    ]

    # NOTE: comparing NaN > x returns False (not NaN) in pandas, so the final `forward_horizon`
    # rows would silently get a bogus label=0 unless we explicitly drop rows with no future price.
    out = out.dropna(subset=feature_cols + ["future_close"]).reset_index(drop=True)
    return out, feature_cols


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data("SYNTHETIC")
    feat_df, cols = build_features(df)
    print(feat_df[cols + ["label"]].head())
    print(f"\n{len(feat_df)} labeled rows, {len(cols)} features")
    print(f"Label balance: {feat_df['label'].mean():.3f} (fraction that went up)")
