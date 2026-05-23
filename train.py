"""
Model Training & Evaluation
Benchmarks XGBoost, LightGBM, and an Isolation Forest ensemble.

KEY FIX: The augmented feature matrix (pipeline output + iso score) is built as a
named pd.DataFrame throughout training so XGBoost/LightGBM store feature names.
Inference must produce the same 28-column named DataFrame or the models raise
ValueError: feature_names mismatch.
"""

import numpy as np
import pandas as pd
import joblib
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    precision_recall_curve, confusion_matrix,
)
from sklearn.ensemble  import IsolationForest
from sklearn.isotonic  import IsotonicRegression

import xgboost  as xgb
import lightgbm as lgb

from feature_engineering import build_feature_pipeline, select_feature_cols

# ── Constant: name of the iso-forest score column (must match inference.py) ───
ISO_COL = "iso_score"

# ─────────────────────────────────────────────────────────────────────────────
# Calibration wrapper (module-level so joblib can pickle it)
# ─────────────────────────────────────────────────────────────────────────────

class _CalibratedWrapper:
    """Fitted classifier + IsotonicRegression calibrator. Drop-in predict_proba."""
    def __init__(self, clf, calibrator):
        self.clf        = clf
        self.calibrator = calibrator

    def predict_proba(self, X):
        raw = self.clf.predict_proba(X)[:, 1]
        cal = self.calibrator.predict(raw)
        return np.column_stack([1 - cal, cal])


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Named-DataFrame builder  ← THE CORE FIX
# ─────────────────────────────────────────────────────────────────────────────

def build_augmented_df(X_feat: np.ndarray, feat_names: list[str], iso) -> pd.DataFrame:
    """
    Combine pipeline output (numpy array, no names) + Isolation Forest score
    into a single named DataFrame.

    - feat_names: 27 column names from fitted ColumnTransformer
    - iso_score appended as the 28th column (name = ISO_COL constant)
    - IsolationForest was fitted on numpy arrays so we pass .values to it
      to avoid the "fitted without feature names" warning

    This named DataFrame is what XGBoost and LightGBM see during .fit(),
    so they store ['merchant_category', ..., 'iso_score'] as feature_names_in_.
    Inference must produce a DataFrame with the same 28 column names.
    """
    X_df      = pd.DataFrame(X_feat, columns=feat_names)
    iso_score = -iso.score_samples(X_df.values).reshape(-1, 1)   # .values → no name warning
    iso_df    = pd.DataFrame(iso_score, columns=[ISO_COL])
    return pd.concat([X_df, iso_df], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Threshold tuner
# ─────────────────────────────────────────────────────────────────────────────

def find_optimal_threshold(y_true, proba, beta=0.5):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    beta2 = beta ** 2
    fbeta  = (1 + beta2) * precision * recall / (beta2 * precision + recall + 1e-9)
    best   = np.argmax(fbeta[:-1])
    return float(thresholds[best]), float(precision[best]), float(recall[best])


# ─────────────────────────────────────────────────────────────────────────────
# Model configs
# ─────────────────────────────────────────────────────────────────────────────

def get_xgb_model(scale_pos_weight):
    return xgb.XGBClassifier(
        n_estimators=600, max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr", early_stopping_rounds=40,
        random_state=42, n_jobs=-1, verbosity=0,
    )

def get_lgbm_model(scale_pos_weight):
    return lgb.LGBMClassifier(
        n_estimators=600, max_depth=7, learning_rate=0.05,
        num_leaves=63, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, reg_alpha=0.1, reg_lambda=1.5,
        is_unbalance=True, metric="average_precision",
        random_state=42, n_jobs=-1, verbosity=-1,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Training orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame, beta: float = 0.5):
    print("\n══════════════════════════════════════════════════")
    print("  FRAUD DETECTION — MODEL TRAINING & EVALUATION")
    print("══════════════════════════════════════════════════\n")

    # ── 1. Split ──────────────────────────────────────────────────────────────
    X_raw = select_feature_cols(df)
    y     = df["is_fraud"].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_raw, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=42)

    n_neg, n_pos = (y_tr == 0).sum(), (y_tr == 1).sum()
    scale_pw     = n_neg / max(n_pos, 1)
    print(f"Train: {len(y_tr):,} | Val: {len(y_val):,} | Test: {len(y_te):,}")
    print(f"Fraud rate (train): {y_tr.mean():.2%} | scale_pos_weight: {scale_pw:.1f}\n")

    # ── 2. Feature pipeline ───────────────────────────────────────────────────
    feat_pipe  = build_feature_pipeline()
    X_tr_feat  = feat_pipe.fit_transform(X_tr)   # numpy array
    X_val_feat = feat_pipe.transform(X_val)
    X_te_feat  = feat_pipe.transform(X_te)

    # Get the 27 column names from the fitted ColumnTransformer
    feat_names = list(feat_pipe.named_steps["cat_encode"].get_feature_names_out())
    print(f"Pipeline produces {len(feat_names)} features + 1 iso_score = {len(feat_names)+1} total\n")

    # ── 3. Isolation Forest ───────────────────────────────────────────────────
    print("[Layer 1] Training Isolation Forest …")
    iso = IsolationForest(n_estimators=200, contamination=0.02,
                          max_features=0.8, random_state=42, n_jobs=-1)
    iso.fit(X_tr_feat)   # fitted on numpy — intentional

    # ── Build named augmented DataFrames (THE FIX) ─────────────────────────
    X_tr_aug  = build_augmented_df(X_tr_feat,  feat_names, iso)
    X_val_aug = build_augmented_df(X_val_feat, feat_names, iso)
    X_te_aug  = build_augmented_df(X_te_feat,  feat_names, iso)
    print(f"Augmented train shape: {X_tr_aug.shape}  columns: {list(X_tr_aug.columns[-3:])}\n")

    results = {}

    # ── 4. XGBoost ────────────────────────────────────────────────────────────
    print("[Layer 2a] Training XGBoost …")
    t0 = time.perf_counter()
    xgb_model = get_xgb_model(scale_pw)
    xgb_model.fit(X_tr_aug, y_tr, eval_set=[(X_val_aug, y_val)], verbose=False)
    xgb_p_te = xgb_model.predict_proba(X_te_aug)[:, 1]
    xgb_auc  = roc_auc_score(y_te, xgb_p_te)
    xgb_ap   = average_precision_score(y_te, xgb_p_te)
    results["XGBoost"] = {"auc": xgb_auc, "ap": xgb_ap, "model": xgb_model, "proba": xgb_p_te}
    print(f"  ROC-AUC: {xgb_auc:.4f} | Avg Precision: {xgb_ap:.4f} | {time.perf_counter()-t0:.1f}s")

    # ── 5. LightGBM ───────────────────────────────────────────────────────────
    print("\n[Layer 2b] Training LightGBM …")
    t0 = time.perf_counter()
    lgbm_model = get_lgbm_model(scale_pw)
    lgbm_model.fit(X_tr_aug, y_tr, eval_set=[(X_val_aug, y_val)],
                   callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(-1)])
    lgbm_p_te = lgbm_model.predict_proba(X_te_aug)[:, 1]
    lgbm_auc  = roc_auc_score(y_te, lgbm_p_te)
    lgbm_ap   = average_precision_score(y_te, lgbm_p_te)
    results["LightGBM"] = {"auc": lgbm_auc, "ap": lgbm_ap, "model": lgbm_model, "proba": lgbm_p_te}
    print(f"  ROC-AUC: {lgbm_auc:.4f} | Avg Precision: {lgbm_ap:.4f} | {time.perf_counter()-t0:.1f}s")

    # ── 6. Ensemble ───────────────────────────────────────────────────────────
    ens_proba = 0.55 * xgb_p_te + 0.45 * lgbm_p_te
    ens_auc   = roc_auc_score(y_te, ens_proba)
    ens_ap    = average_precision_score(y_te, ens_proba)
    results["Ensemble"] = {"auc": ens_auc, "ap": ens_ap, "proba": ens_proba}
    print(f"\n[Ensemble] ROC-AUC: {ens_auc:.4f} | Avg Precision: {ens_ap:.4f}")

    # ── 7. Best model ─────────────────────────────────────────────────────────
    best_name  = max(("XGBoost", "LightGBM", "Ensemble"), key=lambda k: results[k]["ap"])
    best_proba = results[best_name]["proba"]
    print(f"\n✓ Best model: {best_name} (AP = {results[best_name]['ap']:.4f})")

    # ── 8. Threshold ─────────────────────────────────────────────────────────
    thresh, prec, rec = find_optimal_threshold(y_te, best_proba, beta=beta)
    y_pred = (best_proba >= thresh).astype(int)
    print(f"\nOptimal threshold (β={beta}): {thresh:.3f}")
    print(f"Precision: {prec:.3f} | Recall: {rec:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_te, y_pred, target_names=["Legit", "Fraud"]))
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()
    print(f"Confusion Matrix → TP:{tp} | FP:{fp} | FN:{fn} | TN:{tn}")

    # ── 9. Calibrate ─────────────────────────────────────────────────────────
    if best_name in ("XGBoost", "LightGBM"):
        print(f"\n[Calibration] Isotonic calibration on {best_name} …")
        base    = results[best_name]["model"]
        raw_val = base.predict_proba(X_val_aug)[:, 1]
        iso_cal = IsotonicRegression(out_of_bounds="clip")
        iso_cal.fit(raw_val, y_val)
        results[best_name]["calibrated"] = _CalibratedWrapper(base, iso_cal)

    # ── 10. Save artefacts ────────────────────────────────────────────────────
    artefacts = {
        "feature_pipeline": feat_pipe,
        "feat_names":       feat_names,       # 27 pipeline column names
        "iso_col":          ISO_COL,          # "iso_score"
        "isolation_forest": iso,
        "xgb_model":        results["XGBoost"]["model"],
        "lgbm_model":       results["LightGBM"]["model"],
        "best_model_name":  best_name,
        "threshold":        thresh,
        "scale_pos_weight": scale_pw,
        "results_summary":  {k: {"auc": v["auc"], "ap": v["ap"]} for k, v in results.items()},
    }
    for name in ("XGBoost", "LightGBM"):
        if "calibrated" in results.get(name, {}):
            artefacts[f"{name.lower()}_calibrated"] = results[name]["calibrated"]

    # Also save a metrics.json for CI/CD gate
    import json
    metrics = {"roc_auc": results[best_name]["auc"], "avg_precision": results[best_name]["ap"],
               "threshold": thresh, "best_model": best_name}
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    save_path = MODEL_DIR / "fraud_artefacts.pkl"
    joblib.dump(artefacts, save_path, compress=3)
    print(f"\n✓ Artefacts saved → {save_path}")
    print(f"✓ Metrics saved   → {MODEL_DIR / 'metrics.json'}")

    return artefacts, results, (X_te_aug, y_te)


if __name__ == "__main__":
    from data_generator import load_data
    df, _ = load_data()
    train_and_evaluate(df)
