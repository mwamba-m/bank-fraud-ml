"""
FraudSentinel — Setup Script
=============================
Run this once from the folder containing all your downloaded files.
It creates the correct directory structure and copies everything into place.

Usage:
    python setup.py

Expected files in the same folder as this script:
    server.py, auth.py, inference.py, train.py, feature_engineering.py,
    data_generator.py, main.py, fraud_app.html, sample_input.csv
"""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent.resolve()

print("=" * 56)
print("  FraudSentinel Setup")
print("=" * 56)

# ── 1. Create folder structure ────────────────────────────────────────────────
(HERE / "static").mkdir(exist_ok=True)
(HERE / "models").mkdir(exist_ok=True)
print("✓ Created static/ and models/ folders")

# ── 2. Copy fraud_app.html → static/index.html ───────────────────────────────
src_html = HERE / "fraud_app.html"
dst_html = HERE / "static" / "index.html"

if src_html.exists():
    shutil.copy2(src_html, dst_html)
    print(f"✓ Copied fraud_app.html → static/index.html")
elif dst_html.exists():
    print(f"✓ static/index.html already in place")
else:
    print(f"✗ fraud_app.html not found — copy it manually to static/index.html")

# ── 3. Check required Python files ───────────────────────────────────────────
required_py = [
    "server.py", "auth.py", "inference.py",
    "train.py", "feature_engineering.py",
    "data_generator.py", "main.py",
]
missing_py = [f for f in required_py if not (HERE / f).exists()]
if missing_py:
    print(f"\n⚠  Missing Python files: {missing_py}")
    print("   Download them all into the same folder as setup.py")
else:
    print(f"✓ All {len(required_py)} Python files present")

# ── 4. Check sample CSV ───────────────────────────────────────────────────────
if (HERE / "sample_input.csv").exists():
    print("✓ sample_input.csv present")
else:
    print("⚠  sample_input.csv not found — you can still upload your own CSV")

# ── 5. Install dependencies ───────────────────────────────────────────────────
print("\nInstalling dependencies…")
deps = [
    "fastapi", "uvicorn[standard]", "slowapi",
    "python-jose[cryptography]", "bcrypt==4.0.1",
    "python-multipart", "aiofiles", "httpx",
    "scikit-learn>=1.4", "xgboost>=2.0", "lightgbm>=4.3",
    "joblib", "pandas", "numpy", "imbalanced-learn",
]
result = subprocess.run(
    [sys.executable, "-m", "pip", "install"] + deps,
    capture_output=True, text=True
)
if result.returncode == 0:
    print("✓ Dependencies installed")
else:
    print("⚠  Some dependencies failed — check pip output:")
    print(result.stderr[-800:])

# ── 6. Check model artefact ───────────────────────────────────────────────────
pkl = HERE / "models" / "fraud_artefacts.pkl"
if pkl.exists():
    size_mb = pkl.stat().st_size / 1024 / 1024
    print(f"✓ Model artefact found ({size_mb:.1f} MB)")
else:
    print("\n⚠  models/fraud_artefacts.pkl not found")
    print("   Train the model first:")
    print("     python main.py --quick   # fast (~10s)")
    print("     python main.py           # full  (~60s)")

# ── 7. Print final structure ──────────────────────────────────────────────────
print("\n" + "─" * 56)
print("  Final folder structure:")
print("─" * 56)
for p in sorted(HERE.rglob("*")):
    if any(x in str(p) for x in ["__pycache__", ".pyc", "users.db"]):
        continue
    rel = p.relative_to(HERE)
    indent = "  " + "  " * (len(rel.parts) - 1)
    icon = "📁" if p.is_dir() else "📄"
    print(f"{indent}{icon} {rel.name}")

# ── 8. Start instructions ────────────────────────────────────────────────────
print("\n" + "=" * 56)
print("  Ready to start!")
print("=" * 56)
print()
if not pkl.exists():
    print("  Step 1 — Train model (first time only):")
    print("    python main.py --quick")
    print()
print("  Start server:")
print("    python server.py")
print()
print("  Open browser:")
print("    http://localhost:8000              → redirects to app")
print("    http://localhost:8000/static/index.html  → direct")
print("    http://localhost:8000/docs         → Swagger UI")
print()
print("  Default login:")
print("    username: admin")
print("    password: Admin1234!")
print()
