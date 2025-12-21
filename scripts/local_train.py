# scripts/local_train.py
"""
Day-2: Train a local Keras model on one hospital's dataset (client_0.csv)
------------------------------------------------------------
Steps:
1. Load and scale data.
2. Build simple Keras model.
3. Train model with validation split.
4. Save trained model (.h5) and metrics (JSON).
5. Optionally show training curves.
"""

import os
import json
import argparse
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "client_0.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ----- 1. Build model -----
def build_model(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

# ----- 2. Load & preprocess data -----
def load_data(path):
    df = pd.read_csv(path)
    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    # 80-20 split
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    return X_train, y_train, X_val, y_val

# ----- 3. Training function -----
def train_model(epochs=20, batch_size=16, plot=False):
    X_train, y_train, X_val, y_val = load_data(DATA_PATH)
    model = build_model(X_train.shape[1])

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=1
    )

    # Save model
    model_path = os.path.join(MODEL_DIR, "local_model.h5")
    model.save(model_path)
    print(f"\n✅ Model saved to: {model_path}")

    # Save metrics
    log_path = os.path.join(LOG_DIR, "local_train_log.json")
    metrics = {
        "epochs": list(range(1, epochs + 1)),
        "accuracy": [float(x) for x in history.history["accuracy"]],
        "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
        "loss": [float(x) for x in history.history["loss"]],
        "val_loss": [float(x) for x in history.history["val_loss"]],
    }
    with open(log_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"📄 Training log saved to: {log_path}")

    if plot:
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1)
        plt.plot(metrics["epochs"], metrics["accuracy"], label="train acc")
        plt.plot(metrics["epochs"], metrics["val_accuracy"], label="val acc")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.title("Accuracy vs Epoch")

        plt.subplot(1,2,2)
        plt.plot(metrics["epochs"], metrics["loss"], label="train loss")
        plt.plot(metrics["epochs"], metrics["val_loss"], label="val loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Loss vs Epoch")

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    train_model(epochs=args.epochs, plot=args.plot)
