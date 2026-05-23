"""
Feature Engineering & Preprocessing Pipeline
Transforms raw transaction data into model-ready features.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer


# ─────────────────────────────────────────────────────────────────────────────
# Column groups
# ─────────────────────────────────────────────────────────────────────────────

NUMERIC_FEATURES = [
    # 1. Frequency spikes
    "freq_spike_1h",
    "freq_spike_24h",

    # 2. Merchant risk
    "merchant_risk",

    # 3. Device
    "device_switch",

    # 4. Timing
    "timing_deviation_hrs",
    "is_night_txn",

    # 5. Geo
    "dist_from_home_km",
    "foreign_country",
    "country_risk_score",

    # 6. Impossible travel
    "dist_from_last_km",
    "speed_kmh",
    "impossible_travel",

    # 7. Spending
    "spend_deviation_pct",
    "amount_vs_avg_ratio",
    "amount",

    # Temporal
    "tx_hour",
    "tx_dayofweek",
]

CATEGORICAL_FEATURES = [
    "merchant_category",
    "device_type",
    "tx_country",
]

# Clipping thresholds to handle outliers in real-time scoring
CLIP_BOUNDS = {
    "speed_kmh":           (0, 10_000),
    "dist_from_home_km":   (0, 20_000),
    "dist_from_last_km":   (0, 20_000),
    "freq_spike_1h":       (0, 100),
    "freq_spike_24h":      (0, 500),
    "spend_deviation_pct": (-100, 5_000),
    "amount_vs_avg_ratio": (0, 200),
    "amount":              (0, 50_000),
}


# ─────────────────────────────────────────────────────────────────────────────
# Custom transformers
# ─────────────────────────────────────────────────────────────────────────────

class FeatureClipper(BaseEstimator, TransformerMixin):
    """Clips extreme values before scaling to prevent outlier bleed."""

    def __init__(self, bounds: dict):
        self.bounds = bounds

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col, (lo, hi) in self.bounds.items():
            if col in X.columns:
                X[col] = X[col].clip(lo, hi)
        return X


class CyclicalTimeEncoder(BaseEstimator, TransformerMixin):
    """
    Encodes tx_hour and tx_dayofweek as sin/cos pairs so that
    23→0 and 6→7 wrap correctly for the model.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "tx_hour" in X.columns:
            X["tx_hour_sin"] = np.sin(2 * np.pi * X["tx_hour"] / 24)
            X["tx_hour_cos"] = np.cos(2 * np.pi * X["tx_hour"] / 24)
            X = X.drop(columns=["tx_hour"])
        if "tx_dayofweek" in X.columns:
            X["tx_dow_sin"] = np.sin(2 * np.pi * X["tx_dayofweek"] / 7)
            X["tx_dow_cos"] = np.cos(2 * np.pi * X["tx_dayofweek"] / 7)
            X = X.drop(columns=["tx_dayofweek"])
        return X


class InteractionFeatures(BaseEstimator, TransformerMixin):
    """
    Hand-crafted interaction terms motivated by fraud investigation logic.
    Each captures a compound signal that tree models often miss in single splits.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # High-speed AND foreign country → very suspicious
        if "speed_kmh" in X.columns and "foreign_country" in X.columns:
            X["impossible_foreign"] = (X["speed_kmh"] > 900) * X["foreign_country"]

        # Frequency burst AND night transaction
        if "freq_spike_1h" in X.columns and "is_night_txn" in X.columns:
            X["night_burst"] = X["freq_spike_1h"] * X["is_night_txn"]

        # High spend AND device switch
        if "amount_vs_avg_ratio" in X.columns and "device_switch" in X.columns:
            X["device_switch_x_spend"] = X["amount_vs_avg_ratio"] * X["device_switch"]

        # Country risk × high amount
        if "country_risk_score" in X.columns and "amount" in X.columns:
            X["risk_weighted_amount"] = X["country_risk_score"] * X["amount"].clip(0, 50_000)

        # Merchant risk × spend deviation
        if "merchant_risk" in X.columns and "spend_deviation_pct" in X.columns:
            X["merchant_risk_x_spend_dev"] = X["merchant_risk"] * X["spend_deviation_pct"].clip(-100, 5000)

        return X


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline builder
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_pipeline() -> Pipeline:
    """
    Returns a sklearn Pipeline that:
      1. Clips extreme numeric values
      2. Encodes cyclical time features
      3. Creates interaction terms
      4. Imputes / scales numerics
      5. Ordinal-encodes categoricals
    """

    # These are the numeric cols after cyclical encoding drops tx_hour/tx_dayofweek
    extended_numeric = [
        c for c in NUMERIC_FEATURES if c not in ("tx_hour", "tx_dayofweek")
    ] + [
        "tx_hour_sin", "tx_hour_cos",
        "tx_dow_sin",  "tx_dow_cos",
        # interaction terms added dynamically — handled by passthrough
    ]

    numeric_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  RobustScaler()),   # robust to remaining outliers
    ])

    cat_transformer = Pipeline([
        ("impute",  SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="passthrough",   # numerics + interactions pass through after scaling
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline([
        ("clip",         FeatureClipper(CLIP_BOUNDS)),
        ("time_encode",  CyclicalTimeEncoder()),
        ("interactions", InteractionFeatures()),
        ("num_scale",    _NumericOnlyScaler(extended_numeric)),
        ("cat_encode",   preprocessor),
    ])

    return pipeline


class _NumericOnlyScaler(BaseEstimator, TransformerMixin):
    """Scales only the specified numeric columns in a DataFrame."""

    def __init__(self, numeric_cols):
        self.numeric_cols = numeric_cols

    def fit(self, X, y=None):
        present = [c for c in self.numeric_cols if c in X.columns]
        self.scaler_ = RobustScaler()
        self.scaler_.fit(X[present])
        self.fitted_cols_ = present
        return self

    def transform(self, X):
        X = X.copy()
        present = [c for c in self.fitted_cols_ if c in X.columns]
        X[present] = self.scaler_.transform(X[present])
        return X


def select_feature_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the columns the pipeline expects from a raw DataFrame."""
    all_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return df[[c for c in all_cols if c in df.columns]]


if __name__ == "__main__":
    from data_generator import load_data
    df, _ = load_data(n_users=200, n_txns=2000)
    X = select_feature_cols(df)
    pipe = build_feature_pipeline()
    Xt = pipe.fit_transform(X)
    print("Feature matrix shape:", Xt.shape)
    print("dtype:", Xt.dtype)
