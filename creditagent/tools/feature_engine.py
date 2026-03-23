"""
feature_engine.py
Transform raw bank_data / borrower input → normalized feature vector
matching the FEATURES list used during XGBoost training on Taiwan Credit dataset.

The model was trained on 38 features derived from the Taiwan Credit Card dataset.
For real-time scoring, we map persona bank_data fields to these features.
"""

import numpy as np
from typing import Optional

# Must match the training features in data/train_model.py
FEATURES = [
    # Original Taiwan Credit features (23)
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    # Engineered features (15)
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

# Feature labels for explainability
FEATURE_LABELS = {
    "LIMIT_BAL": "Credit limit",
    "SEX": "Gender",
    "EDUCATION": "Education level",
    "MARRIAGE": "Marital status",
    "AGE": "Age",
    "PAY_0": "Repayment status (most recent)",
    "PAY_2": "Repayment status (2 months ago)",
    "PAY_3": "Repayment status (3 months ago)",
    "PAY_4": "Repayment status (4 months ago)",
    "PAY_5": "Repayment status (5 months ago)",
    "PAY_6": "Repayment status (6 months ago)",
    "BILL_AMT1": "Bill amount (most recent)",
    "BILL_AMT2": "Bill amount (2 months ago)",
    "BILL_AMT3": "Bill amount (3 months ago)",
    "BILL_AMT4": "Bill amount (4 months ago)",
    "BILL_AMT5": "Bill amount (5 months ago)",
    "BILL_AMT6": "Bill amount (6 months ago)",
    "PAY_AMT1": "Payment amount (most recent)",
    "PAY_AMT2": "Payment amount (2 months ago)",
    "PAY_AMT3": "Payment amount (3 months ago)",
    "PAY_AMT4": "Payment amount (4 months ago)",
    "PAY_AMT5": "Payment amount (5 months ago)",
    "PAY_AMT6": "Payment amount (6 months ago)",
    "avg_pay_delay": "Average payment delay",
    "max_pay_delay": "Maximum payment delay",
    "num_late_payments": "Number of late payments",
    "num_on_time": "Number of on-time payments",
    "pay_delay_std": "Payment delay variability",
    "total_bill": "Total bill amount (6 months)",
    "avg_bill_amt": "Average bill amount",
    "max_bill_amt": "Maximum bill amount",
    "min_bill_amt": "Minimum bill amount",
    "bill_std": "Bill amount variability",
    "bill_trend": "Bill trend (increasing/decreasing)",
    "total_pay": "Total payment amount (6 months)",
    "avg_pay_amt": "Average payment amount",
    "max_pay_amt": "Maximum payment amount",
    "pay_std": "Payment amount variability",
    "pay_trend": "Payment trend",
    "payment_ratio": "Payment-to-bill ratio",
    "utilization_rate": "Credit utilization rate",
    "credit_per_age": "Credit limit per year of age",
    "income_stability_index": "Income stability index",
    "bill_volatility": "Bill volatility (coefficient of variation)",
    "pay_volatility": "Payment volatility",
    "age_group_encoded": "Age group",
}

# Median imputation values derived from Taiwan Credit dataset
MEDIANS = {
    "LIMIT_BAL": 140000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 34,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 22382.0, "BILL_AMT2": 21200.0, "BILL_AMT3": 20089.0,
    "BILL_AMT4": 19052.0, "BILL_AMT5": 18105.0, "BILL_AMT6": 17071.0,
    "PAY_AMT1": 2000.0, "PAY_AMT2": 2009.0, "PAY_AMT3": 1800.0,
    "PAY_AMT4": 1500.0, "PAY_AMT5": 1500.0, "PAY_AMT6": 1500.0,
    "avg_pay_delay": 0.0, "max_pay_delay": 0, "num_late_payments": 0,
    "num_on_time": 6, "pay_delay_std": 0.0,
    "total_bill": 117899.0, "avg_bill_amt": 19650.0, "max_bill_amt": 22382.0,
    "min_bill_amt": 17071.0, "bill_std": 2000.0, "bill_trend": 5311.0,
    "total_pay": 11309.0, "avg_pay_amt": 1885.0, "max_pay_amt": 2009.0,
    "pay_std": 300.0, "pay_trend": 500.0,
    "payment_ratio": 0.10, "utilization_rate": 0.16, "credit_per_age": 4117.0,
    "income_stability_index": 0.10, "bill_volatility": 0.10,
    "pay_volatility": 0.16, "age_group_encoded": 1,
}


def build_feature_vector(bank_data: Optional[dict], loan_amnt: float = 10_000_000) -> dict:
    """
    Convert raw bank_data (from persona) to model features.
    If bank_data is None (thin-file), use median imputation.

    The persona bank_data maps to Taiwan Credit features as follows:
    - monthly_income -> used to derive LIMIT_BAL, PAY_AMT*
    - dti -> maps to utilization_rate
    - on_time_rate -> maps to PAY_* (repayment status)
    - annual_inc -> derives LIMIT_BAL
    - loan_amnt -> BILL_AMT proxy
    - revol_util -> utilization_rate
    - pub_rec, delinq_2yrs -> num_late_payments
    - inq_last_6mths -> not directly mapped
    - age, gender, education, marriage -> direct mapping

    Parameters
    ----------
    bank_data : dict or None — raw bank data from persona
    loan_amnt : float — requested loan amount

    Returns
    -------
    dict with keys matching FEATURES list
    """
    if bank_data is None:
        # Thin-file borrower → use medians (slightly pessimistic)
        features = {k: float(MEDIANS[k]) for k in FEATURES}
        # Worsen some key indicators for thin-file
        features["PAY_0"] = 0.0
        features["utilization_rate"] = 0.40
        features["payment_ratio"] = 0.05
        features["income_stability_index"] = 0.05
        features["num_late_payments"] = 1.0
        features["num_on_time"] = 5.0
        features["LIMIT_BAL"] = 50000.0
        return features

    # ── Map persona bank_data to Taiwan Credit features ──────────────────
    monthly_inc = bank_data.get("monthly_income", 30_000_000)
    annual_inc = bank_data.get("annual_inc", monthly_inc * 12)
    on_time = bank_data.get("on_time_rate", 0.8)
    dti = bank_data.get("dti", 0.3)
    revol_util = bank_data.get("revol_util", 0.5)
    if revol_util <= 1.0:
        revol_util_pct = revol_util
    else:
        revol_util_pct = revol_util / 100.0
    pub_rec = bank_data.get("pub_rec", 0)
    delinq = bank_data.get("delinq_2yrs", 0)
    age = bank_data.get("age", 34)
    gender = bank_data.get("gender_code", 1)  # 1=male, 2=female
    education = bank_data.get("education_code", 2)  # 1=grad, 2=uni, 3=hs
    marriage = bank_data.get("marriage_code", 2)  # 1=married, 2=single

    # Derive LIMIT_BAL from annual income (Taiwan Credit typically NT$)
    limit_bal = annual_inc / 24000.0 * 5  # rough conversion + multiple

    # Derive repayment status from on_time_rate
    # on_time_rate 1.0 → PAY_* all -1 (paid duly)
    # on_time_rate 0.5 → PAY_* some positive (late)
    pay_status = -1 if on_time > 0.9 else (0 if on_time > 0.7 else int((1.0 - on_time) * 5))

    # Spread pay status with some variation
    pay_0 = pay_status
    pay_2 = max(-1, pay_status - 1) if on_time > 0.8 else pay_status
    pay_3 = max(-1, pay_status - 1) if on_time > 0.7 else pay_status
    pay_4 = pay_status
    pay_5 = max(-1, pay_status - 1)
    pay_6 = max(-1, pay_status - 1)
    pay_vals = [pay_0, pay_2, pay_3, pay_4, pay_5, pay_6]

    # Bill amounts from loan_amnt
    loan_nt = bank_data.get("loan_amnt", loan_amnt) / 24000.0
    bill_base = loan_nt * dti if dti <= 1.0 else loan_nt * (dti / 100.0)
    bill_amts = [bill_base * (1.0 + 0.05 * i) for i in range(6)]

    # Payment amounts from income
    pay_base = monthly_inc / 24000.0 * 0.3  # 30% of monthly income to payments
    pay_amts = [pay_base * (1.0 - 0.02 * i) for i in range(6)]

    # Engineered features
    avg_delay = float(np.mean(pay_vals))
    max_delay = float(max(pay_vals))
    n_late = sum(1 for p in pay_vals if p > 0)
    n_ontime = sum(1 for p in pay_vals if p <= 0)
    delay_std = float(np.std(pay_vals))

    total_bill = sum(bill_amts)
    avg_bill = total_bill / 6
    max_bill = max(bill_amts)
    min_bill = min(bill_amts)
    bill_std_val = float(np.std(bill_amts))
    b_trend = bill_amts[0] - bill_amts[5]

    total_pay_val = sum(pay_amts)
    avg_pay_val = total_pay_val / 6
    max_pay_val = max(pay_amts)
    pay_std_val = float(np.std(pay_amts))
    p_trend = pay_amts[0] - pay_amts[5]

    pay_ratio = total_pay_val / total_bill if total_bill > 0 else 1.0
    pay_ratio = min(pay_ratio, 5.0)

    util_rate = avg_bill / limit_bal if limit_bal > 0 else 0.0
    credit_age = limit_bal / max(age, 18)

    stability = (n_ontime / 6) * min(pay_ratio, 1.0)

    bill_vol = bill_std_val / avg_bill if avg_bill > 0 else 0.0
    pay_vol = pay_std_val / avg_pay_val if avg_pay_val > 0 else 0.0

    age_grp = 0 if age <= 25 else (1 if age <= 35 else (2 if age <= 45 else 3))

    features = {
        "LIMIT_BAL": limit_bal, "SEX": float(gender), "EDUCATION": float(education),
        "MARRIAGE": float(marriage), "AGE": float(age),
        "PAY_0": float(pay_0), "PAY_2": float(pay_2), "PAY_3": float(pay_3),
        "PAY_4": float(pay_4), "PAY_5": float(pay_5), "PAY_6": float(pay_6),
        "BILL_AMT1": bill_amts[0], "BILL_AMT2": bill_amts[1], "BILL_AMT3": bill_amts[2],
        "BILL_AMT4": bill_amts[3], "BILL_AMT5": bill_amts[4], "BILL_AMT6": bill_amts[5],
        "PAY_AMT1": pay_amts[0], "PAY_AMT2": pay_amts[1], "PAY_AMT3": pay_amts[2],
        "PAY_AMT4": pay_amts[3], "PAY_AMT5": pay_amts[4], "PAY_AMT6": pay_amts[5],
        "avg_pay_delay": avg_delay, "max_pay_delay": float(max_delay),
        "num_late_payments": float(n_late + pub_rec + delinq),
        "num_on_time": float(n_ontime),
        "pay_delay_std": delay_std,
        "total_bill": total_bill, "avg_bill_amt": avg_bill,
        "max_bill_amt": max_bill, "min_bill_amt": min_bill,
        "bill_std": bill_std_val, "bill_trend": b_trend,
        "total_pay": total_pay_val, "avg_pay_amt": avg_pay_val,
        "max_pay_amt": max_pay_val, "pay_std": pay_std_val, "pay_trend": p_trend,
        "payment_ratio": pay_ratio, "utilization_rate": util_rate,
        "credit_per_age": credit_age,
        "income_stability_index": stability,
        "bill_volatility": min(bill_vol, 10.0),
        "pay_volatility": min(pay_vol, 10.0),
        "age_group_encoded": float(age_grp),
    }
    return features


def to_array(features: dict) -> np.ndarray:
    """Convert features dict to numpy array in correct column order."""
    return np.array([[features[f] for f in FEATURES]], dtype=np.float32)
