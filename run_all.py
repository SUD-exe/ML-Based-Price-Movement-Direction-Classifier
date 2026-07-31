

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_data
from features import build_features
from train import train_models, print_results
from backtest import backtest_strategy, print_backtest_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="SYNTHETIC")
    parser.add_argument("--use-real-data", action="store_true")
    parser.add_argument("--forward-horizon", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    args = parser.parse_args()

    os.makedirs("output", exist_ok=True)

    # 1. Load data
    df = load_data(args.symbol, use_real_data=args.use_real_data)
    print(f"Loaded {len(df)} rows of price data.\n")

    # 2. Build features
    feat_df, feature_cols = build_features(df, forward_horizon=args.forward_horizon)
    print(f"Built {len(feature_cols)} features across {len(feat_df)} labeled rows.")
    print(f"Label balance (fraction up): {feat_df['label'].mean():.3f}\n")

    # 3. Train models
    results, scaler = train_models(feat_df, feature_cols)
    print_results(results)

    # 4. Pick best model by F1 and backtest it
    best_name = max(results, key=lambda k: results[k]["f1"])
    print(f"\nBest model by F1: {best_name}")
    best = results[best_name]

    bt = backtest_strategy(
        best["test_df"], best["predictions"],
        forward_horizon=args.forward_horizon, cost_bps=args.cost_bps,
    )
    print_backtest_results(bt, args.cost_bps)

    # 5. Plots
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    axes[0].plot(bt["equity_curve"].values)
    axes[0].set_title(f"{best_name} Strategy Equity Curve (cost={args.cost_bps}bps)")
    axes[0].set_xlabel("Trade #")
    axes[0].set_ylabel("Cumulative Return (x)")
    axes[0].grid(alpha=0.3)

    model_names = list(results.keys())
    f1_scores = [results[n]["f1"] for n in model_names]
    axes[1].bar(model_names, f1_scores, color="steelblue")
    axes[1].set_title("Model Comparison (F1 score, holdout set)")
    axes[1].set_ylabel("F1 Score")
    axes[1].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("output/results.png", dpi=120)
    print("\nSaved plots to output/results.png")


if __name__ == "__main__":
    main()
