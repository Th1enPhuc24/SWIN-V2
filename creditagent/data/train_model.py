"""
Train XGBoost model on Taiwan Credit Card dataset (UCI ID 350).
Downloads dataset via ucimlrepo, engineers 35+ features, trains with
5-fold stratified cross-validation and early stopping.

Saves model to models/xgboost_model.pkl
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# ── Feature engineering ──────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer 35+ features from the 23 raw Taiwan Credit columns.

    Raw columns:
      LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
      PAY_0..PAY_6 (repayment status),
      BILL_AMT1..BILL_AMT6, PAY_AMT1..PAY_AMT6
    """
    out = df.copy()

    # ── Original 23 features are already present ──

    # ── Derived payment behavior features ────────────────────────────────
    # Note: Taiwan Credit dataset skips PAY_1, columns are PAY_0, PAY_2-PAY_6
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]  # BILL_AMT1-6
    amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]    # PAY_AMT1-6

    # Average and max payment delay
    out["avg_pay_delay"] = out[pay_cols].mean(axis=1)
    out["max_pay_delay"] = out[pay_cols].max(axis=1)
    out["num_late_payments"] = (out[pay_cols] > 0).sum(axis=1)
    out["num_on_time"] = (out[pay_cols] <= 0).sum(axis=1)
    out["pay_delay_std"] = out[pay_cols].std(axis=1)

    # ── Bill amount features ─────────────────────────────────────────────
    out["total_bill"] = out[bill_cols].sum(axis=1)
    out["avg_bill_amt"] = out[bill_cols].mean(axis=1)
    out["max_bill_amt"] = out[bill_cols].max(axis=1)
    out["min_bill_amt"] = out[bill_cols].min(axis=1)
    out["bill_std"] = out[bill_cols].std(axis=1)

    # Bill trend: last bill - first bill (positive = increasing debt)
    out["bill_trend"] = out["BILL_AMT1"] - out["BILL_AMT6"]

    # ── Payment amount features ──────────────────────────────────────────
    out["total_pay"] = out[amt_cols].sum(axis=1)
    out["avg_pay_amt"] = out[amt_cols].mean(axis=1)
    out["max_pay_amt"] = out[amt_cols].max(axis=1)
    out["pay_std"] = out[amt_cols].std(axis=1)

    # Payment trend
    out["pay_trend"] = out["PAY_AMT1"] - out["PAY_AMT6"]

    # ── Ratio features ───────────────────────────────────────────────────
    # Payment ratio = total_pay / total_bill (financial discipline)
    out["payment_ratio"] = np.where(
        out["total_bill"] > 0,
        out["total_pay"] / out["total_bill"],
        1.0,
    )
    out["payment_ratio"] = out["payment_ratio"].clip(0, 5)  # cap outliers

    # Utilization rate = avg_bill / LIMIT_BAL
    out["utilization_rate"] = np.where(
        out["LIMIT_BAL"] > 0,
        out["avg_bill_amt"] / out["LIMIT_BAL"],
        0.0,
    )

    # Credit-to-age ratio
    out["credit_per_age"] = out["LIMIT_BAL"] / out["AGE"].clip(lower=18)

    # ── Income stability proxy ───────────────────────────────────────────
    # Use payment consistency as a proxy for income stability
    # (consistent payments => stable income)
    out["income_stability_index"] = (
        out["num_on_time"] / len(pay_cols)
    ) * out["payment_ratio"].clip(0, 1)

    # ── Rolling volatility ───────────────────────────────────────────────
    # Approximation: std of bill amounts / mean (coefficient of variation)
    out["bill_volatility"] = np.where(
        out["avg_bill_amt"] > 0,
        out["bill_std"] / out["avg_bill_amt"],
        0.0,
    )
    out["bill_volatility"] = out["bill_volatility"].clip(0, 10)

    out["pay_volatility"] = np.where(
        out["avg_pay_amt"] > 0,
        out["pay_std"] / out["avg_pay_amt"],
        0.0,
    )
    out["pay_volatility"] = out["pay_volatility"].clip(0, 10)

    # ── Age group encoded ────────────────────────────────────────────────
    out["age_group_encoded"] = pd.cut(
        out["AGE"],
        bins=[0, 25, 35, 45, 100],
        labels=[0, 1, 2, 3],
    ).astype(int)

    return out


# The final feature list (35+ features)
FEATURES = [
    # Original (23)
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    # Engineered (15)
    "avg_pay_delay", "max_pay_delay", "num_late_payments", "num_on_time",
    "pay_delay_std",
    "total_bill", "avg_bill_amt", "max_bill_amt", "min_bill_amt", "bill_std",
    "bill_trend",
    "total_pay", "avg_pay_amt", "max_pay_amt", "pay_std",
    "pay_trend",
    "payment_ratio", "utilization_rate", "credit_per_age",
    "income_stability_index", "bill_volatility", "pay_volatility",
    "age_group_encoded",
]


def load_and_prepare() -> pd.DataFrame:
    """Download Taiwan Credit dataset and prepare for training."""
    from ucimlrepo import fetch_ucirepo

    print("Downloading Taiwan Credit Card dataset (UCI ID 350)...")
    dataset = fetch_ucirepo(id=350)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # The target column is 'default.payment.next.month' or 'Y'
    target_col = y.columns[0]
    df = X.copy()
    df["label"] = y[target_col].values

    print(f"Total rows: {len(df):,}")
    print(f"Features: {len(X.columns)}")
    print(f"Label distribution:\n{df['label'].value_counts()}")

    # Rename columns if needed (dataset may use X1, X2, etc.)
    col_map = {}
    expected_cols = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    if "X1" in df.columns:
        col_map = {
            "X1": "LIMIT_BAL", "X2": "SEX", "X3": "EDUCATION",
            "X4": "MARRIAGE", "X5": "AGE",
            "X6": "PAY_0", "X7": "PAY_2", "X8": "PAY_3",
            "X9": "PAY_4", "X10": "PAY_5", "X11": "PAY_6",
            "X12": "BILL_AMT1", "X13": "BILL_AMT2", "X14": "BILL_AMT3",
            "X15": "BILL_AMT4", "X16": "BILL_AMT5", "X17": "BILL_AMT6",
            "X18": "PAY_AMT1", "X19": "PAY_AMT2", "X20": "PAY_AMT3",
            "X21": "PAY_AMT4", "X22": "PAY_AMT5", "X23": "PAY_AMT6",
        }
        df = df.rename(columns=col_map)

    # Engineer features
    print("\nEngineering features...")
    df = engineer_features(df)
    print(f"Total features after engineering: {len(FEATURES)}")

    # Fill any NaN/inf
    for col in FEATURES:
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            df[col] = df[col].fillna(df[col].median())

    return df


def train_with_cv(df: pd.DataFrame):
    """Train XGBoost with 5-fold stratified cross-validation + early stopping."""
    X = df[FEATURES].values
    y = df["label"].values

    print(f"\n{'='*60}")
    print("5-Fold Stratified Cross-Validation")
    print(f"{'='*60}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_aucs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
            eval_metric="auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            early_stopping_rounds=20,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        y_pred = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_pred)
        cv_aucs.append(auc)
        print(f"  Fold {fold}: AUC = {auc:.4f} (best iteration: {model.best_iteration})")

    mean_auc = np.mean(cv_aucs)
    std_auc = np.std(cv_aucs)
    print(f"\n[OK] Mean CV AUC: {mean_auc:.4f} +/- {std_auc:.4f}")

    # Final model trained on full dataset with early stopping
    print(f"\n{'='*60}")
    print("Training final model on full dataset...")
    print(f"{'='*60}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )

    final_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        early_stopping_rounds=20,
    )
    final_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    y_pred = final_model.predict_proba(X_val)[:, 1]
    final_auc = roc_auc_score(y_val, y_pred)
    print(f"\n[OK] Final model AUC: {final_auc:.4f}")

    # Feature importance
    print("\nTop 15 Feature Importances:")
    for feat, imp in sorted(
        zip(FEATURES, final_model.feature_importances_), key=lambda x: -x[1]
    )[:15]:
        print(f"  {feat:<30} {imp:.4f}")

    return final_model


def save(model):
    model_path = MODEL_DIR / "xgboost_model.pkl"
    feat_path = MODEL_DIR / "feature_names.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(feat_path, "wb") as f:
        pickle.dump(FEATURES, f)
    print(f"\n[OK] Model saved -> {model_path}")
    print(f"[OK] Feature names saved -> {feat_path}")


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    df = load_and_prepare()
    model = train_with_cv(df)
    save(model)
    print("\n[DONE] Training complete!")
