import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset



QUICK_MODE = False
DATA_FILE = "Epileptic Seizure Recognition.csv"
RESULTS_FILE = "binary_results.json"
RANDOM_SEED = 42


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class RNNBinaryClassifier(nn.Module):
    def __init__(self, input_size=1, hidden_size=16, num_layers=1,
                 dropout=0.0, nonlinearity="tanh", num_classes=2):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity=nonlinearity,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.drop(out[:, -1, :])
        return self.fc(out)


def get_metrics(logits, y_true):
    proba = F.softmax(logits, dim=1).numpy()
    y_pred = logits.argmax(dim=1).numpy()
    y_true = y_true.numpy()

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    ll = log_loss(y_true, proba, labels=[0, 1])

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)

    return {
        "accuracy": round(float(acc), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "f1": round(float(f1), 4),
        "log_loss": round(float(ll), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def load_balanced_binary_dataset():
    print("Loading EEG dataset...")
    df = pd.read_csv(DATA_FILE)

    features = df.loc[:, "X1":"X178"].values.astype(np.float32)
    original_y = df["y"].values.astype(np.int64)

    # Binary clinical framing: class 1 is seizure; classes 2-5 are non-seizure.
    binary_y = (original_y == 1).astype(np.int64)

    seizure_idx = np.where(binary_y == 1)[0]
    non_seizure_idx = np.where(binary_y == 0)[0]

    rng = np.random.default_rng(RANDOM_SEED)
    sampled_non_seizure_idx = rng.choice(
        non_seizure_idx,
        size=len(seizure_idx),
        replace=False,
    )
    balanced_idx = np.concatenate([seizure_idx, sampled_non_seizure_idx])
    rng.shuffle(balanced_idx)

    X = features[balanced_idx]
    y = binary_y[balanced_idx]

    print(f"  Original samples: {len(df)}")
    print(f"  Balanced binary samples: {len(X)}")
    print(f"  Class 0 non-seizure: {int((y == 0).sum())}")
    print(f"  Class 1 seizure:     {int((y == 1).sum())}")

    return X, y


def preprocess_for_sequence_length(X, y, sequence_step):
    X_seq = X[:, ::sequence_step]
    sequence_length = X_seq.shape[1]

    X_train, X_test, y_train, y_test = train_test_split(
        X_seq,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    # Reshape before standardization so the script explicitly uses RNN format.
    X_train = X_train.reshape(-1, sequence_length, 1)
    X_test = X_test.reshape(-1, sequence_length, 1)

    mean = X_train.mean()
    std = X_train.std()
    X_train = (X_train - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)

    return {
        "X_train": torch.tensor(X_train, dtype=torch.float32),
        "y_train": torch.tensor(y_train, dtype=torch.long),
        "X_test": torch.tensor(X_test, dtype=torch.float32),
        "y_test": torch.tensor(y_test, dtype=torch.long),
        "sequence_length": int(sequence_length),
        "sequence_step": int(sequence_step),
        "standardization": {
            "train_mean": float(mean),
            "train_std": float(std),
        },
    }


def evaluate_in_batches(model, X, y, device, batch_size=256):
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
    logits_list = []
    labels_list = []

    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            logits_list.append(model(xb.to(device)).cpu())
            labels_list.append(yb.cpu())

    logits = torch.cat(logits_list)
    labels = torch.cat(labels_list)
    return get_metrics(logits, labels)


def train_one_experiment(cfg, base_X, base_y, device):
    data = preprocess_for_sequence_length(base_X, base_y, cfg["sequence_step"])
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    model = RNNBinaryClassifier(
        input_size=1,
        hidden_size=cfg["hidden"],
        num_layers=cfg["layers"],
        dropout=cfg["dropout"],
        nonlinearity=cfg["activation"],
        num_classes=2,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    if cfg["optimizer"] == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    elif cfg["optimizer"] == "RMSprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=cfg["lr"])
    else:
        raise ValueError(f"Unsupported optimizer: {cfg['optimizer']}")

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=cfg["batch"],
        shuffle=True,
    )

    epochs = 2 if QUICK_MODE else cfg["epochs"]
    train_loss_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_seen = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            total_seen += xb.size(0)

        avg_loss = total_loss / total_seen
        train_loss_history.append(round(float(avg_loss), 4))
        print(f"    Epoch {epoch:>2}/{epochs} done | train_loss={avg_loss:.4f}")

    return {
        "data": {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "sequence_length": data["sequence_length"],
            "sequence_step": data["sequence_step"],
            "standardization": data["standardization"],
            "train_class_distribution": {
                "non_seizure_0": int((y_train == 0).sum()),
                "seizure_1": int((y_train == 1).sum()),
            },
            "test_class_distribution": {
                "non_seizure_0": int((y_test == 0).sum()),
                "seizure_1": int((y_test == 1).sum()),
            },
        },
        "train_loss_history": train_loss_history,
        "train_final": evaluate_in_batches(model, X_train, y_train, device),
        "test": evaluate_in_batches(model, X_test, y_test, device),
    }


EXPERIMENTS = [
    {"id": 1, "hidden": 8, "layers": 1, "dropout": 0.0, "lr": 1e-3, "batch": 128, "optimizer": "Adam", "epochs": 8, "activation": "tanh", "sequence_step": 4, "purpose": "Small baseline, short sequence"},
    {"id": 2, "hidden": 16, "layers": 1, "dropout": 0.0, "lr": 1e-3, "batch": 128, "optimizer": "Adam", "epochs": 8, "activation": "tanh", "sequence_step": 4, "purpose": "More units, short sequence"},
    {"id": 3, "hidden": 32, "layers": 1, "dropout": 0.0, "lr": 1e-3, "batch": 128, "optimizer": "Adam", "epochs": 8, "activation": "tanh", "sequence_step": 4, "purpose": "Larger hidden size"},
    {"id": 4, "hidden": 16, "layers": 1, "dropout": 0.2, "lr": 1e-3, "batch": 128, "optimizer": "Adam", "epochs": 10, "activation": "tanh", "sequence_step": 4, "purpose": "Light dropout"},
    {"id": 5, "hidden": 16, "layers": 1, "dropout": 0.4, "lr": 1e-3, "batch": 128, "optimizer": "Adam", "epochs": 10, "activation": "tanh", "sequence_step": 4, "purpose": "Heavier dropout"},
    {"id": 6, "hidden": 16, "layers": 1, "dropout": 0.2, "lr": 5e-4, "batch": 128, "optimizer": "Adam", "epochs": 12, "activation": "tanh", "sequence_step": 2, "purpose": "Longer sequence, lower LR"},
    {"id": 7, "hidden": 32, "layers": 1, "dropout": 0.2, "lr": 5e-4, "batch": 128, "optimizer": "Adam", "epochs": 12, "activation": "tanh", "sequence_step": 2, "purpose": "More units, longer sequence"},
    {"id": 8, "hidden": 32, "layers": 1, "dropout": 0.2, "lr": 1e-4, "batch": 64, "optimizer": "Adam", "epochs": 15, "activation": "tanh", "sequence_step": 1, "purpose": "Full sequence, low LR"},
    {"id": 9, "hidden": 16, "layers": 1, "dropout": 0.2, "lr": 1e-3, "batch": 128, "optimizer": "RMSprop", "epochs": 10, "activation": "tanh", "sequence_step": 4, "purpose": "Optimizer comparison"},
    {"id": 10, "hidden": 32, "layers": 2, "dropout": 0.2, "lr": 5e-4, "batch": 128, "optimizer": "RMSprop", "epochs": 12, "activation": "relu", "sequence_step": 2, "purpose": "Two-layer ReLU comparison"},
]


def print_row(label, metrics):
    print(
        f"  {label:<14} acc={metrics['accuracy']:.4f}  "
        f"sens={metrics['sensitivity']:.4f}  spec={metrics['specificity']:.4f}  "
        f"f1={metrics['f1']:.4f}  ll={metrics['log_loss']:.4f}"
    )


def main():
    set_seed()
    if QUICK_MODE:
        print("*** QUICK MODE: 2 epochs per experiment (verification only) ***\n")

    device = torch.device("cpu")
    print(f"Device: {device}\n")

    base_X, base_y = load_balanced_binary_dataset()
    print()

    all_results = []

    for cfg in EXPERIMENTS:
        print("=" * 78)
        print(f"Experiment {cfg['id']:>2}/10 - {cfg['purpose']}")
        print(
            f"  hidden={cfg['hidden']} layers={cfg['layers']} dropout={cfg['dropout']} "
            f"lr={cfg['lr']} batch={cfg['batch']} opt={cfg['optimizer']} "
            f"activation={cfg['activation']} seq_step={cfg['sequence_step']} "
            f"epochs={2 if QUICK_MODE else cfg['epochs']}"
        )
        print("-" * 78)

        t0 = time.time()
        result = train_one_experiment(cfg, base_X, base_y, device)
        elapsed = time.time() - t0

        print(f"\n  Results (elapsed {elapsed:.1f}s):")
        print_row("TRAIN", result["train_final"])
        print_row("TEST", result["test"])
        print()

        all_results.append({
            "config": cfg,
            "elapsed_seconds": round(float(elapsed), 2),
            "results": result,
        })

    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"Results saved to {RESULTS_FILE}\n")

    print("=" * 100)
    print(f"{'FINAL BINARY EEG SUMMARY':^100}")
    print("=" * 100)
    header = (
        f"{'#':>2} {'Hidden':>6} {'Layers':>6} {'Drop':>5} {'LR':>8} {'Opt':>7} "
        f"{'Act':>5} {'Seq':>5} {'Ep':>3} {'Tr-F1':>7} {'Te-F1':>7} "
        f"{'Te-Acc':>7} {'Te-Sens':>8} {'Te-Spec':>8}"
    )
    print(header)
    print("-" * len(header))

    for row in all_results:
        cfg = row["config"]
        res = row["results"]
        tr = res["train_final"]
        te = res["test"]
        print(
            f"{cfg['id']:>2} {cfg['hidden']:>6} {cfg['layers']:>6} "
            f"{cfg['dropout']:>5.1f} {cfg['lr']:>8} {cfg['optimizer']:>7} "
            f"{cfg['activation']:>5} {res['data']['sequence_length']:>5} "
            f"{cfg['epochs']:>3} {tr['f1']:>7.4f} {te['f1']:>7.4f} "
            f"{te['accuracy']:>7.4f} {te['sensitivity']:>8.4f} "
            f"{te['specificity']:>8.4f}"
        )


if __name__ == "__main__":
    main()
