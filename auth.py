"""
Authentication & Authorisation Module
======================================
- SQLite user store (swap for Postgres in production)
- bcrypt password hashing via passlib
- JWT access tokens via python-jose (HS256, 60-min expiry)
- Role-based access: roles = "analyst" | "admin"
- Admins can view all users; analysts can only score
"""

import sqlite3
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import bcrypt as _bcrypt
from jose import JWTError, jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, field_validator

# ── Config ────────────────────────────────────────────────────────────────────
SECRET_KEY    = secrets.token_hex(32)   # rotate on restart in dev; load from env in prod
ALGORITHM     = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

DB_PATH = Path(__file__).parent / "users.db"
bearer = HTTPBearer()


# ── DB bootstrap ──────────────────────────────────────────────────────────────

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                email         TEXT    UNIQUE NOT NULL,
                username      TEXT    UNIQUE NOT NULL,
                hashed_pw     TEXT    NOT NULL,
                role          TEXT    NOT NULL DEFAULT 'analyst',
                is_active     INTEGER NOT NULL DEFAULT 1,
                created_at    TEXT    NOT NULL,
                last_login    TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS score_log (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       INTEGER NOT NULL,
                txn_id        TEXT,
                fraud_prob    REAL,
                risk_level    TEXT,
                is_fraud      INTEGER,
                scored_at     TEXT    NOT NULL,
                latency_ms    REAL
            )
        """)
        conn.commit()
    # Seed one admin account if table is empty
    with get_db() as conn:
        if not conn.execute("SELECT 1 FROM users").fetchone():
            conn.execute("""
                INSERT INTO users (email, username, hashed_pw, role, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                "admin@fraudsentinel.ai",
                "admin",
                hash_password("Admin1234!"),
                "admin",
                datetime.now(timezone.utc).isoformat(),
            ))
            conn.commit()


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email:    str
    username: str
    password: str
    role:     str = "analyst"   # default; admins promote later

    @field_validator("password")
    @classmethod
    def password_strength(cls, v):
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters")
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain an uppercase letter")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain a digit")
        return v

    @field_validator("username")
    @classmethod
    def username_format(cls, v):
        if len(v) < 3 or len(v) > 32:
            raise ValueError("Username must be 3–32 characters")
        if not v.replace("_","").replace("-","").isalnum():
            raise ValueError("Username may only contain letters, digits, _ and -")
        return v.lower()

    @field_validator("role")
    @classmethod
    def role_allowed(cls, v):
        if v not in ("analyst", "admin"):
            raise ValueError("role must be 'analyst' or 'admin'")
        return v


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    expires_in:   int = ACCESS_TOKEN_EXPIRE_MINUTES * 60
    username:     str
    role:         str


class UserOut(BaseModel):
    id:         int
    email:      str
    username:   str
    role:       str
    is_active:  bool
    created_at: str
    last_login: Optional[str]


# ── Password helpers ──────────────────────────────────────────────────────────

def hash_password(pw: str) -> str:
    return _bcrypt.hashpw(pw.encode(), _bcrypt.gensalt()).decode()

def verify_password(plain: str, hashed: str) -> bool:
    try:
        return _bcrypt.checkpw(plain.encode(), hashed.encode())
    except Exception:
        return False


# ── JWT helpers ───────────────────────────────────────────────────────────────

def create_access_token(data: dict) -> str:
    payload = data.copy()
    payload["exp"] = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload["iat"] = datetime.now(timezone.utc)
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token invalid or expired",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ── FastAPI dependencies ──────────────────────────────────────────────────────

def get_current_user(creds: HTTPAuthorizationCredentials = Depends(bearer)) -> dict:
    payload = decode_token(creds.credentials)
    sub = payload.get("sub")
    if not sub:
        raise HTTPException(status_code=401, detail="Invalid token payload")
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, username, email, role, is_active FROM users WHERE username = ?", (sub,)
        ).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="User not found")
    if not row["is_active"]:
        raise HTTPException(status_code=403, detail="Account deactivated")
    return dict(row)


def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


# ── CRUD ─────────────────────────────────────────────────────────────────────

def register_user(req: RegisterRequest) -> UserOut:
    with get_db() as conn:
        existing = conn.execute(
            "SELECT 1 FROM users WHERE username=? OR email=?",
            (req.username, req.email)
        ).fetchone()
        if existing:
            raise HTTPException(status_code=409, detail="Username or email already registered")
        conn.execute("""
            INSERT INTO users (email, username, hashed_pw, role, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (req.email, req.username, hash_password(req.password),
              req.role, datetime.now(timezone.utc).isoformat()))
        conn.commit()
        row = conn.execute(
            "SELECT * FROM users WHERE username=?", (req.username,)
        ).fetchone()
    return UserOut(**dict(row))


def login_user(req: LoginRequest) -> TokenResponse:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username=?", (req.username.lower(),)
        ).fetchone()
    if not row or not verify_password(req.password, row["hashed_pw"]):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    if not row["is_active"]:
        raise HTTPException(status_code=403, detail="Account deactivated")
    # Update last_login
    with get_db() as conn:
        conn.execute("UPDATE users SET last_login=? WHERE id=?",
                     (datetime.now(timezone.utc).isoformat(), row["id"]))
        conn.commit()
    token = create_access_token({"sub": row["username"], "role": row["role"]})
    return TokenResponse(access_token=token, username=row["username"], role=row["role"])


def log_score(user_id: int, txn_id: str, prob: float,
              risk: str, is_fraud: bool, latency_ms: float):
    with get_db() as conn:
        conn.execute("""
            INSERT INTO score_log (user_id, txn_id, fraud_prob, risk_level, is_fraud, scored_at, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, txn_id, prob, risk, int(is_fraud),
              datetime.now(timezone.utc).isoformat(), latency_ms))
        conn.commit()
