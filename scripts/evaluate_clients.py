

import os
import json
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ---------- PATH SETUP ----------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------- MODEL FUNCTION ----------
def build_model(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

# ---------- TRAINING FUNCTION ----------
def train_on_client(csv_path, client_id, epochs=15, batch_size=16):
    df = pd.read_csv(csv_path)
    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = build_model(X.shape[1])

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=0
    )

    model_path = os.path.join(MODEL_DIR, f"client_{client_id}_model.h5")
    model.save(model_path)

    final_acc = history.history["val_accuracy"][-1]
    final_loss = history.history["val_loss"][-1]

    print(f"Client {client_id}: val_acc={final_acc:.3f}, val_loss={final_loss:.3f}")

    return {
        "client_id": client_id,
        "model_path": model_path,
        "val_accuracy": float(final_acc),
        "val_loss": float(final_loss),
        "history": history.history
    }

# ---------- MAIN EXECUTION ----------
def main(data_prefix="client", num_clients=3, epochs=15):
    results = []
    for i in range(num_clients):
        csv_path = os.path.join(DATA_DIR, f"{data_prefix}_{i}.csv")
        if not os.path.exists(csv_path):
            print(f"⚠️ Missing file: {csv_path}")
            continue
        print(f"\n--- Training on {csv_path} ---")
        client_result = train_on_client(csv_path, i, epochs=epochs)
        results.append(client_result)

    # Save results
    log_path = os.path.join(LOG_DIR, f"{data_prefix}_metrics.json")
    with open(log_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n📊 Metrics saved to: {log_path}")

    # Plot comparison
    plt.figure(figsize=(6,4))
    ids = [r["client_id"] for r in results]
    accs = [r["val_accuracy"] for r in results]
    plt.bar(ids, accs, color="skyblue")
    plt.xlabel("Client ID")
    plt.ylabel("Validation Accuracy")
    plt.title(f"Accuracy per Client ({data_prefix.upper()} data)")
    plt.ylim(0,1)
    plt.xticks(ids, [f"C{i}" for i in ids])
    plot_path = os.path.join(PLOT_DIR, f"{data_prefix}_comparison.png")
    plt.savefig(plot_path)
    print(f"📈 Comparison plot saved to: {plot_path}")
    plt.show()

if __name__ == "__main__":
    # For Non-IID data, use prefix="client"
    # For IID comparison later, use prefix="iid_client"
    main(data_prefix="client", num_clients=3, epochs=15)
    # main(data_prefix="iid_client", num_clients=3, epochs=15)

