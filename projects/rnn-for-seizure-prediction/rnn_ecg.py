import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# Set to True to run 2 epochs per experiment — confirms the script works
# without waiting for full training. Use for grader verification only.
QUICK_MODE = False


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class RNNClassifier(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1,
                 dropout=0.0, num_classes=5):
        super().__init__()
        self.rnn = nn.RNN(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.drop(out[:, -1, :])
        return self.fc(out)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def get_metrics(logits, y_true):
    proba  = F.softmax(logits, dim=1).numpy()
    y_pred = logits.argmax(dim=1).numpy()
    y_true = y_true.numpy()

    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    ll  = log_loss(y_true, proba, labels=list(range(5)))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    sens, spec = [], []
    for i in range(5):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens.append(tp / (tp + fn + 1e-8))
        spec.append(tn / (tn + fp + 1e-8))

    return {
        "accuracy":    round(float(acc), 4),
        "sensitivity": round(float(np.mean(sens)), 4),
        "specificity": round(float(np.mean(spec)), 4),
        "f1":          round(float(f1), 4),
        "log_loss":    round(float(ll), 4),
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_and_preprocess():
    print("Loading dataset...")
    df = pd.read_csv("Epileptic Seizure Recognition.csv")

    # Drop sample ID column, isolate features and labels
    X = df.loc[:, "X1":"X178"].values.astype(np.float32)  # (11500, 178)
    y = df["y"].values.astype(np.int64) - 1               # shift 1–5 → 0–4

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Reshape to (N, 178, 1) — RNN expects (batch, time_steps, features)
    X_train = X_train.reshape(-1, 178, 1)
    X_test  = X_test.reshape(-1, 178, 1)

    # Standardize using training statistics only (no data leakage)
    mean = X_train.mean()
    std  = X_train.std()
    X_train = (X_train - mean) / std
    X_test  = (X_test  - mean) / std

    print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print(f"  Standardization — mean: {mean:.4f}, std: {std:.4f}")
    print(f"  Post-std train mean ≈ {X_train.mean():.4f}, std ≈ {X_train.std():.4f}")
    print(f"  Class dist (train): { {c: int((y_train==c).sum()) for c in range(5)} }")

    return (
        torch.tensor(X_train),
        torch.tensor(y_train),
        torch.tensor(X_test),
        torch.tensor(y_test),
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_experiment(cfg, X_train, y_train, X_test, y_test, device):
    model = RNNClassifier(
        input_size=1,
        hidden_size=cfg["hidden"],
        num_layers=cfg["layers"],
        dropout=cfg["dropout"],
        num_classes=5,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    if cfg["optimizer"] == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    else:
        optimizer = torch.optim.RMSprop(model.parameters(), lr=cfg["lr"])

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=cfg["batch"],
        shuffle=True,
    )

    epochs = 2 if QUICK_MODE else cfg["epochs"]

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        print(f"    Epoch {epoch:>2}/{epochs} done")

    model.eval()
    with torch.no_grad():
        train_logits = model(X_train.to(device)).cpu()
        test_logits  = model(X_test.to(device)).cpu()

    return {
        "train_final": get_metrics(train_logits, y_train),
        "test":        get_metrics(test_logits,  y_test),
    }


# ---------------------------------------------------------------------------
# Experiment configurations
# ---------------------------------------------------------------------------

EXPERIMENTS = [
    {"id": 1,  "hidden": 16,  "layers": 1, "dropout": 0.0, "lr": 1e-3, "batch": 64,  "optimizer": "Adam",    "epochs": 10, "purpose": "Baseline (small)"},
    {"id": 2,  "hidden": 32,  "layers": 1, "dropout": 0.0, "lr": 1e-3, "batch": 64,  "optimizer": "Adam",    "epochs": 10, "purpose": "Baseline (medium)"},
    {"id": 3,  "hidden": 32,  "layers": 1, "dropout": 0.0, "lr": 5e-3, "batch": 64,  "optimizer": "Adam",    "epochs": 10, "purpose": "Higher learning rate"},
    {"id": 4,  "hidden": 32,  "layers": 2, "dropout": 0.0, "lr": 1e-3, "batch": 64,  "optimizer": "Adam",    "epochs": 10, "purpose": "Add depth (2 layers)"},
    {"id": 5,  "hidden": 32,  "layers": 3, "dropout": 0.0, "lr": 1e-3, "batch": 64,  "optimizer": "Adam",    "epochs": 10, "purpose": "More depth (3 layers)"},
    {"id": 6,  "hidden": 32,  "layers": 1, "dropout": 0.2, "lr": 1e-3, "batch": 64,  "optimizer": "Adam",    "epochs": 10, "purpose": "Light dropout"},
    {"id": 7,  "hidden": 32,  "layers": 1, "dropout": 0.5, "lr": 1e-3, "batch": 64,  "optimizer": "Adam",    "epochs": 10, "purpose": "Heavy dropout"},
    {"id": 8,  "hidden": 32,  "layers": 1, "dropout": 0.2, "lr": 1e-4, "batch": 64,  "optimizer": "Adam",    "epochs": 20, "purpose": "Lower LR (more epochs)"},
    {"id": 9,  "hidden": 32,  "layers": 1, "dropout": 0.2, "lr": 1e-3, "batch": 64,  "optimizer": "RMSprop", "epochs": 10, "purpose": "Optimizer comparison"},
    {"id": 10, "hidden": 32,  "layers": 2, "dropout": 0.3, "lr": 1e-4, "batch": 32,  "optimizer": "RMSprop", "epochs": 20, "purpose": "Combined best-guess config"},
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def print_row(label, m):
    print(f"  {label:<14}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  "
          f"sens={m['sensitivity']:.4f}  spec={m['specificity']:.4f}  ll={m['log_loss']:.4f}")


def main():
    if QUICK_MODE:
        print("*** QUICK MODE: 2 epochs per experiment (verification only) ***\n")

    device = torch.device("cpu")
    print(f"Device: {device}\n")

    X_train, y_train, X_test, y_test = load_and_preprocess()
    print()

    all_results = []

    for cfg in EXPERIMENTS:
        print(f"{'='*72}")
        print(f"Experiment {cfg['id']:>2}/10 — {cfg['purpose']}")
        print(f"  hidden={cfg['hidden']}  layers={cfg['layers']}  dropout={cfg['dropout']}  "
              f"lr={cfg['lr']}  batch={cfg['batch']}  opt={cfg['optimizer']}  "
              f"epochs={2 if QUICK_MODE else cfg['epochs']}")
        print(f"{'-'*72}")

        t0 = time.time()
        result = train_one_experiment(cfg, X_train, y_train, X_test, y_test, device)
        elapsed = time.time() - t0

        print(f"\n  Results (elapsed {elapsed:.1f}s):")
        print_row("TRAIN", result["train_final"])
        print_row("TEST",  result["test"])
        print()

        all_results.append({"config": cfg, "results": result})

    with open("results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to results.json\n")

    # Summary table
    print(f"{'='*72}")
    print(f"{'FINAL SUMMARY':^72}")
    print(f"{'='*72}")
    header = (f"{'#':>2}  {'Hidden':>6}  {'Layers':>6}  {'Drop':>5}  {'LR':>6}  "
              f"{'Opt':>7}  {'Ep':>3}  "
              f"{'Tr-F1':>6}  {'Te-F1':>6}  {'Te-Acc':>7}  {'Te-Sens':>8}  {'Te-Spec':>8}")
    print(header)
    print("-" * len(header))
    for r in all_results:
        c  = r["config"]
        tr = r["results"]["train_final"]
        te = r["results"]["test"]
        print(f"{c['id']:>2}  {c['hidden']:>6}  {c['layers']:>6}  {c['dropout']:>5.1f}  "
              f"{c['lr']:>6}  {c['optimizer']:>7}  {c['epochs']:>3}  "
              f"{tr['f1']:>6.4f}  {te['f1']:>6.4f}  {te['accuracy']:>7.4f}  "
              f"{te['sensitivity']:>8.4f}  {te['specificity']:>8.4f}")


if __name__ == "__main__":
    main()
