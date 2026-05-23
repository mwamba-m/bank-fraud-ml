"""
Real-Time Inference Engine
Scores individual transactions in <5ms using pre-loaded artefacts.

FEATURE NAME FIX: The augmented matrix is built as a named pd.DataFrame
using the exact column names stored in artefacts["feat_names"] + artefacts["iso_col"].
This guarantees XGBoost/LightGBM receive the same feature names they saw at fit() time.
"""

import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from dataclasses import dataclass, field
from collections import deque
from typing import Optional

MODEL_PATH = Path(__file__).parent / "models" / "fraud_artefacts.pkl"


# ─────────────────────────────────────────────────────────────────────────────
# Response schema
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FraudScore:
    txn_id:             str
    fraud_probability:  float
    is_fraud:           bool
    risk_level:         str        # LOW / MEDIUM / HIGH / CRITICAL
    triggered_signals:  list
    latency_ms:         float
    model_version:      str = "ensemble_v1"
    recommendation:     str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Signal interpreter
# ─────────────────────────────────────────────────────────────────────────────

SIGNAL_RULES = [
    ("freq_spike_1h",        lambda v: v > 5,   "Transaction frequency spike (>5 txn/hr)"),
    ("unusual_merchant",     lambda v: v == 1,  "Unusual merchant category for user"),
    ("merchant_risk",        lambda v: v == 1,  "High-risk merchant category"),
    ("device_switch",        lambda v: v == 1,  "Device switch detected"),
    ("is_night_txn",         lambda v: v == 1,  "Abnormal timing (night transaction)"),
    ("timing_deviation_hrs", lambda v: v > 6,   "Timing deviation from user pattern"),
    ("dist_from_home_km",    lambda v: v > 500, "Geolocation far from home (>500km)"),
    ("foreign_country",      lambda v: v == 1,  "Foreign country transaction"),
    ("country_risk_score",   lambda v: v > 0.2, "High-risk country"),
    ("impossible_travel",    lambda v: v == 1,  "Impossible travel speed detected"),
    ("speed_kmh",            lambda v: v > 900, "Speed >900 km/h between transactions"),
    ("spend_deviation_pct",  lambda v: v > 200, "Spend >200% above user average"),
    ("amount_vs_avg_ratio",  lambda v: v > 5,   "Amount 5× above user typical spend"),
]

def interpret_signals(row: dict) -> list:
    triggered = []
    for col, rule, label in SIGNAL_RULES:
        val = row.get(col)
        if val is not None:
            try:
                if rule(float(val)):
                    triggered.append(label)
            except (TypeError, ValueError):
                pass
    return triggered

def risk_level(prob: float) -> tuple:
    if prob < 0.15:
        return "LOW",      "Approve — monitor passively"
    elif prob < 0.40:
        return "MEDIUM",   "Approve with step-up authentication (e.g. OTP)"
    elif prob < 0.70:
        return "HIGH",     "Hold for review — contact cardholder"
    else:
        return "CRITICAL", "Block transaction — escalate to fraud team"


# ─────────────────────────────────────────────────────────────────────────────
# Scorer
# ─────────────────────────────────────────────────────────────────────────────

class FraudScorer:
    """
    Loads artefacts once, scores transactions in microseconds.
    Uses named DataFrames throughout — no raw numpy arrays passed to models.
    """

    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artefacts not found at {model_path}. Run train.py first.")

        print(f"[FraudScorer] Loading artefacts from {model_path} …")
        art = joblib.load(model_path)

        self.feat_pipe   = art["feature_pipeline"]
        self.iso         = art["isolation_forest"]
        self.feat_names  = art["feat_names"]       # 27 pipeline column names
        self.iso_col     = art["iso_col"]           # "iso_score"
        self.aug_cols    = self.feat_names + [self.iso_col]  # 28 total

        # Prefer calibrated models; fall back to raw
        self.xgb  = art.get("xgboost_calibrated") or art["xgb_model"]
        self.lgbm = art.get("lightgbm_calibrated") or art["lgbm_model"]

        self.threshold    = art["threshold"]
        self.best_name    = art["best_model_name"]
        self.results_summ = art.get("results_summary", {})
        self._latencies: deque = deque(maxlen=1000)

        print(f"[FraudScorer] Ready. Best model: {self.best_name} | "
              f"Threshold: {self.threshold:.3f} | "
              f"Features: {len(self.aug_cols)} (incl. {self.iso_col})")
        for name, m in self.results_summ.items():
            print(f"  {name}: AUC={m['auc']:.4f} | AP={m['ap']:.4f}")

    # ── Core: build the named augmented DataFrame ──────────────────────────
    def _augment(self, X_raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the feature pipeline then append the Isolation Forest score.

        Steps:
          1. feat_pipe.transform() → numpy array (27 cols, no names)
          2. Wrap in named DataFrame using self.feat_names
          3. Pass .values to iso.score_samples() (iso was fitted on numpy)
          4. Append iso score as column self.iso_col ("iso_score")
          5. Return 28-column named DataFrame — exact match for model's feature_names_in_
        """
        X_feat   = self.feat_pipe.transform(X_raw_df)
        X_df     = pd.DataFrame(X_feat, columns=self.feat_names,
                                index=X_raw_df.index)
        iso_vals = -self.iso.score_samples(X_df.values).reshape(-1, 1)
        iso_df   = pd.DataFrame(iso_vals, columns=[self.iso_col],
                                index=X_raw_df.index)
        return pd.concat([X_df, iso_df], axis=1)

    # ── Single transaction ─────────────────────────────────────────────────
    def score(self, txn: dict) -> FraudScore:
        t_start  = time.perf_counter()
        row_df   = pd.DataFrame([txn])
        X_aug    = self._augment(row_df)

        xgb_p  = self.xgb.predict_proba(X_aug)[0, 1]
        lgbm_p = self.lgbm.predict_proba(X_aug)[0, 1]
        prob   = float(0.55 * xgb_p + 0.45 * lgbm_p)

        is_fraud = prob >= self.threshold
        level, recommendation = risk_level(prob)
        signals  = interpret_signals(txn)
        lat_ms   = (time.perf_counter() - t_start) * 1000
        self._latencies.append(lat_ms)

        return FraudScore(
            txn_id            = str(txn.get("txn_id", "unknown")),
            fraud_probability = round(prob, 4),
            is_fraud          = bool(is_fraud),
            risk_level        = level,
            triggered_signals = signals,
            latency_ms        = round(lat_ms, 3),
            recommendation    = recommendation,
        )

    # ── Batch scoring ──────────────────────────────────────────────────────
    def score_batch(self, txns: list) -> list:
        t_start  = time.perf_counter()
        df       = pd.DataFrame(txns)
        X_aug    = self._augment(df)

        xgb_p  = self.xgb.predict_proba(X_aug)[:, 1]
        lgbm_p = self.lgbm.predict_proba(X_aug)[:, 1]
        probs  = 0.55 * xgb_p + 0.45 * lgbm_p

        batch_ms = (time.perf_counter() - t_start) * 1000
        per_ms   = batch_ms / max(len(txns), 1)

        scores = []
        for i, (txn, prob) in enumerate(zip(txns, probs)):
            prob = float(prob)
            is_fraud = prob >= self.threshold
            level, rec = risk_level(prob)
            scores.append(FraudScore(
                txn_id            = str(txn.get("txn_id", f"batch_{i}")),
                fraud_probability = round(prob, 4),
                is_fraud          = bool(is_fraud),
                risk_level        = level,
                triggered_signals = interpret_signals(txn),
                latency_ms        = round(per_ms, 3),
                recommendation    = rec,
            ))
        return scores

    @property
    def p99_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        return float(np.percentile(list(self._latencies), 99))


# ─────────────────────────────────────────────────────────────────────────────
# CLI smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data_generator import load_data
    from feature_engineering import select_feature_cols
    import warnings
    warnings.filterwarnings("error")   # any warning = fail

    df, _ = load_data(n_users=100, n_txns=500)
    scorer = FraudScorer()
    feat_cols = select_feature_cols(df).columns.tolist()

    print("\n── Single scores ──")
    for _, row in df.sample(5, random_state=1).iterrows():
        txn = row[feat_cols + ["txn_id"]].to_dict()
        r   = scorer.score(txn)
        print(f"  {r.txn_id} | prob={r.fraud_probability:.4f} | "
              f"{r.risk_level:8s} | {r.latency_ms:.2f}ms")

    print("\n── Batch benchmark (500 txns) ──")
    txns = [row[feat_cols + ["txn_id"]].to_dict()
            for _, row in df.iterrows()]
    import time as _t
    t0 = _t.perf_counter()
    out = scorer.score_batch(txns)
    ms = (_t.perf_counter() - t0) * 1000
    print(f"  {len(out)} txns in {ms:.1f}ms → {ms/len(out):.3f}ms each")
    print(f"  Fraud flagged: {sum(r.is_fraud for r in out)}")
    print("\nCLEAN — no warnings raised")
