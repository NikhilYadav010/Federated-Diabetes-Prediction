# scripts/evaluate_global.py
"""
DAY-4 (Part-B): Evaluate Global Model
------------------------------------
- Loads global_model.h5
- Evaluates on test dataset
- Prints accuracy & loss
"""

import os
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

# ---------- PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

TEST_DATA = os.path.join(DATA_DIR, "test.csv")
GLOBAL_MODEL_PATH = os.path.join(MODEL_DIR, "global_model.h5")

def main():
    print("\n🔹 Loading test data...")
    df = pd.read_csv(TEST_DATA)

    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print("🔹 Loading global model...")
    model = load_model(GLOBAL_MODEL_PATH)

    print("🔹 Evaluating global model...")
    loss, accuracy = model.evaluate(X, y, verbose=0)

    print("\n✅ GLOBAL MODEL PERFORMANCE")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Loss     : {loss:.4f}")

if __name__ == "__main__":
    main()

