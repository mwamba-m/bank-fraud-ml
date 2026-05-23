"""
Synthetic Bank Fraud Data Generator
Generates realistic transaction data covering all 7 fraud signals.
"""

import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime, timedelta
import random

fake = Faker()
rng = np.random.default_rng(42)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

N_USERS          = 2_000
N_TRANSACTIONS   = 200_000
FRAUD_RATE       = 0.018   # 1.8% — realistic for card fraud

MERCHANT_CATS = [
    "grocery", "restaurant", "petrol", "pharmacy", "electronics",
    "travel", "entertainment", "retail", "online_gaming", "crypto_exchange",
    "atm_withdrawal", "wire_transfer",
]
HIGH_RISK_CATS = {"crypto_exchange", "wire_transfer", "online_gaming"}

COUNTRIES = ["GB", "US", "DE", "FR", "ES", "NL", "NG", "RU", "CN", "BR"]
COUNTRY_RISK = {
    "GB": 0.02, "US": 0.03, "DE": 0.02, "FR": 0.02, "ES": 0.03,
    "NL": 0.03, "NG": 0.35, "RU": 0.40, "CN": 0.30, "BR": 0.25,
}

DEVICE_TYPES = ["mobile_ios", "mobile_android", "desktop", "tablet", "pos_terminal"]


# ─────────────────────────────────────────────────────────────────────────────
# User profiles
# ─────────────────────────────────────────────────────────────────────────────

def build_user_profiles(n: int) -> pd.DataFrame:
    profiles = {
        "user_id":          [f"U{i:05d}" for i in range(n)],
        "home_country":     rng.choice(["GB", "US", "DE", "FR", "ES"], n),
        "home_lat":         rng.uniform(40, 55, n),
        "home_lon":         rng.uniform(-5, 15, n),
        "avg_spend":        rng.lognormal(mean=4.5, sigma=0.8, size=n),   # £/$ per txn
        "usual_merchants":  [
            rng.choice(MERCHANT_CATS, size=rng.integers(2, 6), replace=False).tolist()
            for _ in range(n)
        ],
        "usual_devices":    [
            rng.choice(DEVICE_TYPES, size=rng.integers(1, 3), replace=False).tolist()
            for _ in range(n)
        ],
        "typical_tx_hour_mean": rng.uniform(9, 20, n),   # peak hour
        "tx_per_day_avg":       rng.uniform(1, 8, n),
    }
    return pd.DataFrame(profiles).set_index("user_id")


# ─────────────────────────────────────────────────────────────────────────────
# Feature helpers
# ─────────────────────────────────────────────────────────────────────────────

def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised haversine distance."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


# ─────────────────────────────────────────────────────────────────────────────
# Transaction generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_transactions(profiles: pd.DataFrame, n_txns: int, fraud_rate: float) -> pd.DataFrame:
    records = []
    user_ids = profiles.index.tolist()

    # State per user: last txn time, last device, last location
    user_state: dict = {}

    base_dt = datetime(2024, 1, 1)

    for i in range(n_txns):
        uid      = rng.choice(user_ids)
        prof     = profiles.loc[uid]
        is_fraud = rng.random() < fraud_rate

        # ── timestamp ────────────────────────────────────────────────────────
        if uid not in user_state:
            user_state[uid] = {
                "last_ts":     base_dt + timedelta(days=float(rng.uniform(0, 30))),
                "last_device": rng.choice(prof["usual_devices"]),
                "last_lat":    prof["home_lat"],
                "last_lon":    prof["home_lon"],
                "tx_count_1h": 0,
                "tx_count_24h": 0,
                "last_merchant": rng.choice(prof["usual_merchants"]),
            }

        state = user_state[uid]

        # Normal inter-arrival: exponential based on daily rate
        inter_hours = rng.exponential(24.0 / max(prof["tx_per_day_avg"], 0.5))
        if is_fraud:
            inter_hours *= rng.choice([0.05, 0.1, 0.5])   # burst

        ts = state["last_ts"] + timedelta(hours=float(inter_hours))
        hour = ts.hour

        # ── abnormal timing ───────────────────────────────────────────────────
        if is_fraud and rng.random() < 0.5:
            hour = int(rng.choice(range(1, 5)))   # 1–4 AM
            ts   = ts.replace(hour=hour)

        timing_deviation = abs(hour - prof["typical_tx_hour_mean"])

        # ── device ───────────────────────────────────────────────────────────
        if is_fraud and rng.random() < 0.6:
            unusual_devices = [d for d in DEVICE_TYPES if d not in prof["usual_devices"]]
            device = rng.choice(unusual_devices) if unusual_devices else rng.choice(DEVICE_TYPES)
            device_switch = 1
        else:
            device = rng.choice(prof["usual_devices"])
            device_switch = int(device != state["last_device"])

        # ── geolocation ───────────────────────────────────────────────────────
        if is_fraud and rng.random() < 0.55:
            # Far-away country
            foreign = rng.choice([c for c in COUNTRIES if c != prof["home_country"]])
            tx_lat  = rng.uniform(0, 60)
            tx_lon  = rng.uniform(-20, 140)
            tx_country = foreign
        else:
            # Near home with small jitter
            tx_lat  = prof["home_lat"]  + rng.normal(0, 0.5)
            tx_lon  = prof["home_lon"]  + rng.normal(0, 0.5)
            tx_country = prof["home_country"]

        dist_from_home = haversine_km(
            prof["home_lat"], prof["home_lon"], tx_lat, tx_lon
        )
        dist_from_last = haversine_km(
            state["last_lat"], state["last_lon"], tx_lat, tx_lon
        )

        # ── impossible travel ─────────────────────────────────────────────────
        hours_since_last = max(inter_hours, 0.01)
        speed_kmh        = dist_from_last / hours_since_last
        impossible_travel = int(speed_kmh > 900)   # faster than commercial flight

        # ── merchant ─────────────────────────────────────────────────────────
        if is_fraud and rng.random() < 0.6:
            merchant_cat   = rng.choice(list(HIGH_RISK_CATS | {"electronics", "atm_withdrawal"}))
            unusual_merchant = 1
        else:
            merchant_cat   = rng.choice(prof["usual_merchants"])
            unusual_merchant = int(merchant_cat not in prof["usual_merchants"])

        # ── amount ───────────────────────────────────────────────────────────
        if is_fraud:
            amount = float(rng.lognormal(mean=np.log(prof["avg_spend"] * rng.uniform(3, 30)), sigma=0.5))
        else:
            amount = float(rng.lognormal(mean=np.log(max(prof["avg_spend"], 1.0)), sigma=0.4))

        spend_deviation = (amount - prof["avg_spend"]) / max(prof["avg_spend"], 1.0)

        # ── frequency spike ───────────────────────────────────────────────────
        # Simple rolling: increment counters (reset heuristically)
        state["tx_count_1h"]  += 1
        state["tx_count_24h"] += 1
        if hours_since_last > 1:
            state["tx_count_1h"] = 1
        if hours_since_last > 24:
            state["tx_count_24h"] = 1

        freq_spike_1h  = state["tx_count_1h"]
        freq_spike_24h = state["tx_count_24h"]

        # ── country risk ─────────────────────────────────────────────────────
        country_risk_score = COUNTRY_RISK.get(tx_country, 0.1)

        # ── build record ─────────────────────────────────────────────────────
        records.append({
            # Identifiers
            "txn_id":                 f"T{i:08d}",
            "user_id":                uid,
            "timestamp":              ts,

            # Raw fields (for feature engineering)
            "amount":                 round(amount, 2),
            "merchant_category":      merchant_cat,
            "device_type":            device,
            "tx_country":             tx_country,
            "tx_lat":                 round(tx_lat, 5),
            "tx_lon":                 round(tx_lon, 5),
            "tx_hour":                hour,
            "tx_dayofweek":           ts.weekday(),

            # ── 7 engineered fraud signals ──
            # 1. Transaction frequency spikes
            "freq_spike_1h":          freq_spike_1h,
            "freq_spike_24h":         freq_spike_24h,

            # 2. Unusual merchant activity
            "unusual_merchant":       unusual_merchant,
            "merchant_risk":          float(merchant_cat in HIGH_RISK_CATS),

            # 3. Device switching patterns
            "device_switch":          device_switch,

            # 4. Abnormal transaction timing
            "timing_deviation_hrs":   round(timing_deviation, 2),
            "is_night_txn":           int(hour < 6 or hour >= 23),

            # 5. Geolocation inconsistencies
            "dist_from_home_km":      round(dist_from_home, 2),
            "foreign_country":        int(tx_country != prof["home_country"]),
            "country_risk_score":     country_risk_score,

            # 6. Impossible travel
            "dist_from_last_km":      round(dist_from_last, 2),
            "speed_kmh":              round(speed_kmh, 2),
            "impossible_travel":      impossible_travel,

            # 7. Sudden spending pattern deviations
            "spend_deviation_pct":    round(spend_deviation * 100, 2),
            "amount_vs_avg_ratio":    round(amount / max(prof["avg_spend"], 1.0), 3),

            # Target
            "is_fraud":               int(is_fraud),
        })

        # Update state
        state["last_ts"]       = ts
        state["last_device"]   = device
        state["last_lat"]      = tx_lat
        state["last_lon"]      = tx_lon
        state["last_merchant"] = merchant_cat

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def load_data(n_users=N_USERS, n_txns=N_TRANSACTIONS, fraud_rate=FRAUD_RATE):
    print(f"[DataGen] Building {n_users:,} user profiles …")
    profiles = build_user_profiles(n_users)

    print(f"[DataGen] Generating {n_txns:,} transactions (fraud rate ≈ {fraud_rate:.1%}) …")
    df = generate_transactions(profiles, n_txns, fraud_rate)

    actual_rate = df["is_fraud"].mean()
    print(f"[DataGen] Done. Actual fraud rate: {actual_rate:.2%} | Shape: {df.shape}")
    return df, profiles


if __name__ == "__main__":
    df, profiles = load_data()
    print(df[df["is_fraud"] == 1].head(3).T)
