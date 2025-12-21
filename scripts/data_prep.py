

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
COLS = ["Preg", "Glucose", "BP", "Skin", "Insulin", "BMI", "Pedigree", "Age", "Outcome"]

def download_dataset(url=URL):
    print("Downloading dataset...")
    df = pd.read_csv(url, names=COLS)
    print("Downloaded. Shape:", df.shape)
    return df

def save_train_test(df, test_size=0.2, random_state=42):
    train, test = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df["Outcome"])
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    print(f"Saved train ({len(train)}) -> {train_path}")
    print(f"Saved test  ({len(test)}) -> {test_path}")
    return train, test

def create_label_skew_partitions(df, num_clients=3, shuffle_seed=123):
    """
    Simple label-skew (Non-IID): split positives and negatives separately and
    give each client a different share. This creates different positive ratios.
    """
    print(f"Creating {num_clients} label-skew partitions...")
    pos = df[df.Outcome == 1].sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
    neg = df[df.Outcome == 0].sample(frac=1, random_state=shuffle_seed+1).reset_index(drop=True)

    pos_splits = np.array_split(pos, num_clients)
    neg_splits = np.array_split(neg, num_clients)

    clients = {}
    for i in range(num_clients):
        part = pd.concat([pos_splits[i], neg_splits[i]]).sample(frac=1, random_state=shuffle_seed+i).reset_index(drop=True)
        clients[i] = part
    return clients

def create_iid_partitions(df, num_clients=3, shuffle_seed=999):
    """
    IID partitions: shuffle whole dataset and split into equal parts.
    """
    print(f"Creating {num_clients} IID partitions...")
    shuffled = df.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
    splits = np.array_split(shuffled, num_clients)
    clients = {i: splits[i].reset_index(drop=True) for i in range(num_clients)}
    return clients

def save_clients(clients, prefix="client"):
    for i, df in clients.items():
        path = os.path.join(DATA_DIR, f"{prefix}_{i}.csv")
        df.to_csv(path, index=False)
        print(f"Saved client {i} -> {path} (samples: {len(df)}, pos ratio: {df.Outcome.mean():.3f})")

def write_summary(summary, fname="partitions_summary.json"):
    path = os.path.join(LOG_DIR, fname)
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved partitions summary ->", path)

def main():
    df = download_dataset()
    train, test = save_train_test(df)

    # Create partitions
    num_clients = 3
    iid_clients = create_iid_partitions(train, num_clients=num_clients)
    noniid_clients = create_label_skew_partitions(train, num_clients=num_clients)

    # Save clients (both variants)
    save_clients(iid_clients, prefix="iid_client")
    save_clients(noniid_clients, prefix="client")

    # Save summary
    summary = {
        "total_samples": int(len(train)),
        "num_clients": num_clients,
        "iid": {str(i): {"samples": int(len(iid_clients[i])), "pos_ratio": float(iid_clients[i].Outcome.mean())} for i in iid_clients},
        "noniid": {str(i): {"samples": int(len(noniid_clients[i])), "pos_ratio": float(noniid_clients[i].Outcome.mean())} for i in noniid_clients}
    }
    write_summary(summary)

if __name__ == "__main__":
    main()
