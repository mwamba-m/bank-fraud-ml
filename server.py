"""
FraudSentinel — FastAPI Server
================================
Endpoints
---------
POST /auth/register          Register a new user (open)
POST /auth/login             Login → JWT (open, rate-limited: 5/min)
GET  /auth/me                Current user info (authenticated)
GET  /admin/users            List all users (admin only)

POST /score                  Score a single transaction (authenticated, 30/min)
POST /score/batch            Score a batch (≤100 txns) (authenticated, 10/min)
GET  /score/history          Caller's score history (authenticated)
GET  /health                 Health check (open)
GET  /metrics                Model metrics from metrics.json (authenticated)

Rate limiting via SlowAPI (Redis-optional; falls back to in-memory).
"""

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

import warnings
warnings.filterwarnings("ignore")

from auth import (
    init_db, get_current_user, require_admin,
    register_user, login_user, log_score,
    RegisterRequest, LoginRequest, TokenResponse, UserOut,
    get_db,
)
from inference import FraudScorer

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
MODEL_PATH  = BASE_DIR / "models" / "fraud_artefacts.pkl"
METRICS_PATH= BASE_DIR / "models" / "metrics.json"
STATIC_DIR  = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

# ── Rate limiter (in-memory, no Redis needed for dev) ────────────────────────
limiter = Limiter(key_func=get_remote_address, default_limits=["200/minute"])

# ── Scorer singleton ─────────────────────────────────────────────────────────
scorer: Optional[FraudScorer] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once at startup."""
    global scorer
    init_db()
    print("[startup] Initialising DB …")
    if MODEL_PATH.exists():
        scorer = FraudScorer(MODEL_PATH)
        print(f"[startup] FraudScorer ready — threshold {scorer.threshold:.3f}")
    else:
        print(f"[startup] WARNING: model not found at {MODEL_PATH}. /score will return 503.")
    yield
    print("[shutdown] Cleaning up …")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FraudSentinel API",
    description="Real-time bank transaction fraud detection — XGBoost + LightGBM ensemble",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # tighten to your domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the HTML frontend from /static/
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class TransactionIn(BaseModel):
    """Raw input features — exactly what the feature pipeline expects."""
    txn_id:              Optional[str] = None
    merchant_category:   str
    device_type:         str
    tx_country:          str
    amount:              float
    tx_hour:             int
    tx_dayofweek:        int
    freq_spike_1h:       float
    freq_spike_24h:      float
    unusual_merchant:    float = 0.0
    merchant_risk:       float
    device_switch:       float
    timing_deviation_hrs: float
    is_night_txn:        float
    dist_from_home_km:   float
    foreign_country:     float
    country_risk_score:  float
    dist_from_last_km:   float
    speed_kmh:           float
    impossible_travel:   float
    spend_deviation_pct: float
    amount_vs_avg_ratio: float

    @field_validator("tx_hour")
    @classmethod
    def valid_hour(cls, v):
        if not 0 <= v <= 23:
            raise ValueError("tx_hour must be 0–23")
        return v

    @field_validator("tx_dayofweek")
    @classmethod
    def valid_dow(cls, v):
        if not 0 <= v <= 6:
            raise ValueError("tx_dayofweek must be 0–6")
        return v

    @field_validator("amount")
    @classmethod
    def positive_amount(cls, v):
        if v < 0:
            raise ValueError("amount must be non-negative")
        return v


class BatchIn(BaseModel):
    transactions: list[TransactionIn]

    @field_validator("transactions")
    @classmethod
    def max_batch(cls, v):
        if len(v) > 100:
            raise ValueError("Batch size must be ≤ 100 transactions")
        return v


class FraudScoreOut(BaseModel):
    txn_id:             str
    fraud_probability:  float
    is_fraud:           bool
    risk_level:         str
    triggered_signals:  list[str]
    recommendation:     str
    latency_ms:         float
    model_version:      str
    scored_by:          str
    scored_at:          str


class BatchOut(BaseModel):
    count:        int
    fraud_count:  int
    results:      list[FraudScoreOut]
    total_ms:     float


# ── Helpers ───────────────────────────────────────────────────────────────────

def _require_scorer():
    if scorer is None:
        raise HTTPException(status_code=503,
                            detail="Model not loaded. Run train.py first.")

def _txn_to_dict(txn: TransactionIn) -> dict:
    return txn.model_dump()

def _score_to_out(score, user: dict, txn_id: str) -> FraudScoreOut:
    return FraudScoreOut(
        txn_id            = score.txn_id or txn_id or "unknown",
        fraud_probability = score.fraud_probability,
        is_fraud          = score.is_fraud,
        risk_level        = score.risk_level,
        triggered_signals = score.triggered_signals,
        recommendation    = score.recommendation,
        latency_ms        = score.latency_ms,
        model_version     = score.model_version,
        scored_by         = user["username"],
        scored_at         = datetime.now(timezone.utc).isoformat(),
    )


# ── Frontend routes ─────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    """Redirect bare root to the frontend app."""
    return RedirectResponse(url="/static/index.html")


@app.get("/app", include_in_schema=False)
async def serve_app():
    """Serve the frontend directly (alias)."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "index.html not found in static/ folder. "
                "Copy fraud_app.html → static/index.html next to server.py"
            ),
        )
    return FileResponse(str(html_path), media_type="text/html")


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {
        "status":       "ok",
        "model_loaded": scorer is not None,
        "threshold":    scorer.threshold if scorer else None,
        "timestamp":    datetime.now(timezone.utc).isoformat(),
    }


# ── Auth routes ───────────────────────────────────────────────────────────────

@app.post("/auth/register", response_model=UserOut, tags=["Auth"],
          summary="Register a new user account")
@limiter.limit("10/minute")
async def register(request: Request, body: RegisterRequest):
    """
    Open endpoint. Creates a new analyst account.
    Passwords must be ≥8 chars, contain an uppercase letter and a digit.
    """
    return register_user(body)


@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"],
          summary="Login and receive a JWT access token")
@limiter.limit("5/minute")
async def login(request: Request, body: LoginRequest):
    """
    Rate-limited to 5 attempts/minute per IP to prevent brute-force.
    Returns a Bearer token valid for 60 minutes.
    """
    return login_user(body)


@app.get("/auth/me", response_model=UserOut, tags=["Auth"],
         summary="Get current authenticated user info")
async def me(user: dict = Depends(get_current_user)):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user["id"],)).fetchone()
    return UserOut(**dict(row))


# ── Admin routes ──────────────────────────────────────────────────────────────

@app.get("/admin/users", response_model=list[UserOut], tags=["Admin"],
         summary="List all registered users (admin only)")
async def list_users(user: dict = Depends(require_admin)):
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
    return [UserOut(**dict(r)) for r in rows]


@app.get("/admin/score-log", tags=["Admin"],
         summary="Full scoring audit log (admin only)")
async def score_log(limit: int = 100, user: dict = Depends(require_admin)):
    with get_db() as conn:
        rows = conn.execute(
            "SELECT sl.*, u.username FROM score_log sl "
            "JOIN users u ON sl.user_id = u.id "
            "ORDER BY sl.scored_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


# ── Model metrics ─────────────────────────────────────────────────────────────

@app.get("/metrics", tags=["System"],
         summary="Trained model metrics (authenticated)")
async def model_metrics(user: dict = Depends(get_current_user)):
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found")
    return json.loads(METRICS_PATH.read_text())


# ── Scoring routes ────────────────────────────────────────────────────────────

@app.post("/score", response_model=FraudScoreOut, tags=["Scoring"],
          summary="Score a single transaction")
@limiter.limit("30/minute")
async def score_single(
    request: Request,
    txn: TransactionIn,
    user: dict = Depends(get_current_user),
):
    """
    Accepts raw input features, runs them through the feature engineering
    pipeline and the XGBoost + LightGBM ensemble (loaded from pickle),
    and returns a FraudScore with probability, risk level, and signals.

    Rate-limited to 30 requests/minute per IP.
    """
    _require_scorer()
    txn_dict = _txn_to_dict(txn)
    if not txn_dict.get("txn_id"):
        txn_dict["txn_id"] = f"api_{int(time.time()*1000)}"

    result = scorer.score(txn_dict)
    out    = _score_to_out(result, user, txn_dict["txn_id"])

    log_score(user["id"], out.txn_id, out.fraud_probability,
              out.risk_level, out.is_fraud, out.latency_ms)
    return out


@app.post("/score/batch", response_model=BatchOut, tags=["Scoring"],
          summary="Score a batch of up to 100 transactions")
@limiter.limit("10/minute")
async def score_batch(
    request: Request,
    body: BatchIn,
    user: dict = Depends(get_current_user),
):
    """
    Vectorised batch scoring — faster per-transaction than calling /score in a loop.
    Maximum 100 transactions per request. Rate-limited to 10 requests/minute.
    """
    _require_scorer()
    t_start   = time.perf_counter()
    txn_dicts = [_txn_to_dict(t) for t in body.transactions]
    for i, d in enumerate(txn_dicts):
        if not d.get("txn_id"):
            d["txn_id"] = f"batch_{i}_{int(time.time()*1000)}"

    results  = scorer.score_batch(txn_dicts)
    total_ms = (time.perf_counter() - t_start) * 1000

    outs = [_score_to_out(r, user, txn_dicts[i]["txn_id"]) for i, r in enumerate(results)]

    # Log each result
    for out in outs:
        log_score(user["id"], out.txn_id, out.fraud_probability,
                  out.risk_level, out.is_fraud, out.latency_ms)

    return BatchOut(
        count       = len(outs),
        fraud_count = sum(1 for o in outs if o.is_fraud),
        results     = outs,
        total_ms    = round(total_ms, 2),
    )


@app.get("/score/history", tags=["Scoring"],
         summary="Scoring history for the current user")
async def score_history(
    limit: int = 50,
    user: dict  = Depends(get_current_user),
):
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM score_log WHERE user_id=? ORDER BY scored_at DESC LIMIT ?",
            (user["id"], limit)
        ).fetchall()
    return [dict(r) for r in rows]


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
