# scripts/fedavg.py
"""
DAY-4: Federated Averaging (FedAvg)
----------------------------------
- Loads local client models
- Applies Federated Averaging
- Creates a global model
"""

import os
import numpy as np
from tensorflow.keras.models import load_model

# ---------- PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

CLIENT_MODELS = [
    os.path.join(MODEL_DIR, "client_0_model.h5"),
    os.path.join(MODEL_DIR, "client_1_model.h5"),
    os.path.join(MODEL_DIR, "client_2_model.h5"),
]

GLOBAL_MODEL_PATH = os.path.join(MODEL_DIR, "global_model.h5")

# ---------- SAMPLE COUNTS (from Day-3) ----------
# Number of samples used by each hospital
CLIENT_SAMPLES = [205, 205, 204]   # change only if your data changes


def federated_average(models, sample_counts):
    """
    Apply FedAvg on list of models
    """
    total_samples = sum(sample_counts)

    # Extract weights from each model
    weights = [model.get_weights() for model in models]

    # Initialize global weights
    avg_weights = []

    for layer_weights in zip(*weights):
        weighted_sum = np.zeros_like(layer_weights[0])
        for i in range(len(models)):
            weighted_sum += (sample_counts[i] / total_samples) * layer_weights[i]
        avg_weights.append(weighted_sum)

    return avg_weights


def main():
    print("\n🔹 Loading client models...")
    client_models = [load_model(path) for path in CLIENT_MODELS]

    print("🔹 Applying Federated Averaging...")
    global_weights = federated_average(client_models, CLIENT_SAMPLES)

    print("🔹 Creating global model...")
    global_model = client_models[0]
    global_model.set_weights(global_weights)

    global_model.save(GLOBAL_MODEL_PATH)
    print(f"✅ Global model saved at: {GLOBAL_MODEL_PATH}")


if __name__ == "__main__":
    main()
