#!/usr/bin/env python3
# =========================================================
# Model  120: Currency Exchange Rate Risk Classifier
# Domain : Finance & Crypto
# File   : currency_exchange_rate_risk_classifier.onnx
# Output : fx_risk_score
# =========================================================
# Classifies whether a currency pair carries elevated short-term exchange rate risk.
#
# Input features (shape [1, 5]):
#   [0] volatility_norm                — 30-day historical volatility / 30%
#   [1] political_risk                 — Country political risk score 0–1
#   [2] interest_rate_diff             — Interest rate differential / 10%
#   [3] current_account_deficit        — CA deficit as % GDP / 10
#   [4] reserve_coverage_inv           — 1 - FX_reserves / 3months_imports
#
# Score < 0.5 → LOW FX RISK ✅
# Score ≥ 0.5 → HIGH FX RISK ⚠️
#
# Run : py run_currency_exchange_rate_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "currency_exchange_rate_risk_classifier.onnx")

print(f"\nLoading currency_exchange_rate_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH FX RISK ⚠️" if score >= 0.5 else "LOW FX RISK ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Currency Exchange Rate Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Stable major pair", "values": [0.1, 0.1, 0.2, 0.1, 0.0], "expected": "LOW FX RISK"},
    {"label": "EM crisis currency", "values": [0.9, 0.9, 0.8, 0.8, 0.9], "expected": "HIGH FX RISK"},
    {"label": "Moderate EM currency", "values": [0.5, 0.5, 0.5, 0.4, 0.4], "expected": "HIGH FX RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: volatility_norm, political_risk, interest_rate_diff, current_account_deficit, reserve_coverage_inv\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
