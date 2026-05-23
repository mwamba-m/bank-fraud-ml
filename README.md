# FraudSentinel — Startup Guide

## Install dependencies
```bash
pip install fastapi uvicorn slowapi python-jose[cryptography] passlib[bcrypt] python-multipart aiofiles scikit-learn xgboost lightgbm joblib pandas numpy imbalanced-learn
```

## Train the model (if not already done)
```bash
python main.py --quick   # 10K txns, ~10 seconds
# or
python main.py           # 200K txns, full training
```

## Start the API server
```bash
python server.py
# Server runs at http://localhost:8000
# Docs at    http://localhost:8000/docs
```

## Open the frontend
Open browser → http://localhost:8000/static/index.html

## Default admin credentials
- Username: admin
- Password: Admin1234!

## API rate limits (SlowAPI)
- POST /auth/login    → 5/minute per IP
- POST /auth/register → 10/minute per IP
- POST /score         → 30/minute per IP
- POST /score/batch   → 10/minute per IP

## Sample input CSV
Use sample_input.csv — contains raw feature columns only (no model outputs).
