"""
Train models for all 3 clients
"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

def build_model(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def load_and_train(client_id, epochs=20, batch_size=16):
    print(f"\n{'='*50}")
    print(f"Training Client {client_id}")
    print(f"{'='*50}")
    
    # Load data
    data_path = os.path.join(DATA_DIR, f"client_{client_id}.csv")
    df = pd.read_csv(data_path)
    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values
    
    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Split
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    # Build and train
    model = build_model(X_train.shape[1])
    model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    # Save
    model_path = os.path.join(MODEL_DIR, f"client_{client_id}_model.h5")
    model.save(model_path)
    print(f"✅ Client {client_id} model saved to: {model_path}")

if __name__ == "__main__":
    for client_id in [0, 1, 2]:
        load_and_train(client_id)
    
    print("\n" + "="*50)
    print("✅ All client models trained successfully!")
    print("="*50)
