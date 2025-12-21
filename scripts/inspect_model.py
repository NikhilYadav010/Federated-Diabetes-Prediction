# scripts/inspect_model.py
"""
Inspect and compare all client models (.h5)
--------------------------------------------
- Loads each client's saved model
- Prints architecture summary
- Reads training metrics from logs
- Displays a comparison table
"""

import os
import json
import pandas as pd
from tensorflow.keras.models import load_model

# ---------- PATH SETUP ----------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# ---------- LOAD METRICS ----------
def load_metrics(metrics_file="client_metrics.json"):
    path = os.path.join(LOG_DIR, metrics_file)
    if not os.path.exists(path):
        print(f"⚠️ Metrics file not found: {path}")
        return []
    with open(path, "r") as f:
        data = json.load(f)
    return data

# ---------- INSPECT MODELS ----------
def inspect_models(num_clients=3, metrics_file="client_metrics.json"):
    print("\n📘 Inspecting all client models...")
    metrics_data = load_metrics(metrics_file)

    records = []

    for i in range(num_clients):
        model_path = os.path.join(MODEL_DIR, f"client_{i}_model.h5")
        if not os.path.exists(model_path):
            print(f"⚠️ Model file missing: {model_path}")
            continue

        # Load model
        model = load_model(model_path)
        print(f"\n🧠 Model Summary for Client {i}:")
        model.summary()

        # Find accuracy from metrics
