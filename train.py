
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler


def time_based_split(df: pd.DataFrame, test_frac: float = 0.2):
    split_idx = int(len(df) * (1 - test_frac))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test


def train_models(feat_df: pd.DataFrame, feature_cols: list):
    train_df, test_df = time_based_split(feat_df)

    X_train, y_train = train_df[feature_cols], train_df["label"]
    X_test, y_test = test_df[feature_cols], test_df["label"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        X_tr = X_train_scaled if name == "Logistic Regression" else X_train
        X_te = X_test_scaled if name == "Logistic Regression" else X_test

        model.fit(X_tr, y_train)
        preds = model.predict(X_te)

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
            "predictions": preds,
            "test_df": test_df,
        }

    return results, scaler


def print_results(results: dict):
    print("\n" + "=" * 60)
    print("MODEL EVALUATION (time-based holdout set)")
    print("=" * 60)
    for name, r in results.items():
        print(f"\n{name}:")
        print(f"  Accuracy:  {r['accuracy']:.4f}")
        print(f"  Precision: {r['precision']:.4f}")
        print(f"  Recall:    {r['recall']:.4f}")
        print(f"  F1:        {r['f1']:.4f}")
    print("\nNote: accuracy near 0.50-0.53 on real minute-level data is EXPECTED and honest.")
    print("Be suspicious of anything above ~0.58 — check for lookahead bias first.")


if __name__ == "__main__":
    from data_loader import load_data
    from features import build_features

    df = load_data("SYNTHETIC")
    feat_df, feature_cols = build_features(df)
    results, scaler = train_models(feat_df, feature_cols)
    print_results(results)
