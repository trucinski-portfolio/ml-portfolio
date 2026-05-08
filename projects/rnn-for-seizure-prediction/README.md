# CS722 Assignment 3 - Binary EEG Seizure Detection with an RNN

This project implements a simple Recurrent Neural Network (RNN) in PyTorch for
binary EEG seizure detection. The primary script is `rnn_eeg_binary.py`, which
uses the Epileptic Seizure Recognition dataset as a clinically meaningful
sequence-classification task:

```text
class 1 = epileptic seizure activity
class 0 = no epileptic seizure activity
```

The folder also contains `rnn_ecg.py`, an earlier 5-class experiment. That
version kept the original five EEG states and reached only about 41% test
accuracy with a simple vanilla RNN. For the final/report-aligned workflow, the
task was reframed as seizure vs. non-seizure because that is the more relevant
clinical monitoring question.

---

## Quick Start

### 1. Install dependencies

```bash
pip install torch pandas numpy scikit-learn
```

### 2. Confirm the dataset is present

```text
cs722-homework3/
└── Epileptic Seizure Recognition.csv
```

### 3. Run the binary EEG experiments

```bash
python rnn_eeg_binary.py
```

The script runs 10 RNN configurations and writes the full results to:

```text
binary_results.json
```

### Optional quick verification

To verify the full pipeline quickly, set this flag near the top of
`rnn_eeg_binary.py`:

```python
QUICK_MODE = True
```

Quick mode runs 2 epochs per configuration. Full mode uses each experiment's
configured epoch count.

---

## Dataset

| Property | Value |
|---|---|
| Name | Epileptic Seizure Recognition |
| Source | UCI ML Repository / Kaggle (`harunshimanto`) |
| File | `Epileptic Seizure Recognition.csv` |
| Original samples | 11,500 EEG segments |
| Original time steps | 178 EEG amplitude readings per sample |
| Features per time step | 1 EEG amplitude value |
| Original output | 5 EEG condition classes |
| Final task type | Binary sequence classification |
| Final output | `0 = non-seizure`, `1 = seizure` |

Each row is one EEG segment represented by 178 ordered amplitude values
(`X1` through `X178`). The first column is a sample identifier and is not used
as an input feature.

---

## Why the Binary Script Was Created

The original dataset has five classes:

| Original label | Binary label | Meaning |
|---:|---:|---|
| 1 | 1 | Epileptic seizure activity |
| 2 | 0 | Non-seizure EEG from tumor area |
| 3 | 0 | Non-seizure EEG from healthy brain area |
| 4 | 0 | Non-seizure EEG, eyes closed |
| 5 | 0 | Non-seizure EEG, eyes open |

The earlier 5-class RNN script, `rnn_ecg.py`, was useful as an initial attempt
but did not perform strongly with a simple vanilla RNN. The best 5-class result
was about 41% test accuracy. In a clinical monitoring context, the more direct
question is whether the current EEG segment shows seizure activity or not.

Therefore, `rnn_eeg_binary.py` combines original classes 2, 3, 4, and 5 into
binary class 0 (no epileptic seizure activity), while original class 1 becomes
binary class 1 (epileptic seizure activity).

---

## Balanced Binary Dataset Construction

The binary mapping creates an imbalanced dataset:

| Binary class | Source labels | Count |
|---:|---|---:|
| 1 | Original class 1 | 2,300 |
| 0 | Original classes 2-5 | 9,200 |

To avoid training a model that favors the larger non-seizure class, the script
uses a balanced dataset:

```text
2,300 seizure samples
+ 2,300 randomly sampled non-seizure samples
= 4,600 final balanced samples
```

The non-seizure samples are selected with `RANDOM_SEED = 42` for
reproducibility.

---

## Data Preprocessing

`rnn_eeg_binary.py` performs the following preprocessing steps:

1. Loads `Epileptic Seizure Recognition.csv`.
2. Selects EEG sequence columns `X1` through `X178`.
3. Converts labels to binary:
   - original `y == 1` -> binary `1` seizure
   - original `y in {2, 3, 4, 5}` -> binary `0` non-seizure
4. Balances the binary dataset by downsampling the non-seizure class.
5. Uses a stratified 80/20 train/test split.
6. Reshapes the input into RNN format:

```text
samples x time steps x features
```

For the full sequence this is:

```text
(samples, 178, 1)
```

7. Standardizes using training-set statistics only, then applies the same mean
   and standard deviation to both train and test data.
8. Tests multiple sequence lengths by taking every 1st, 2nd, or 4th EEG reading:

| `sequence_step` | Sequence length | Meaning |
|---:|---:|---|
| 1 | 178 | Full EEG sequence |
| 2 | 89 | Every second EEG reading |
| 4 | 45 | Every fourth EEG reading |

Sequence length is treated as one of the RNN experiment parameters.

---

## Model Architecture

The model is intentionally simple and uses PyTorch's built-in `nn.RNN`.

```text
Input: (batch, sequence_length, 1)
              |
              v
          nn.RNN
   input_size=1, hidden_size=H
   num_layers=L, tanh or ReLU
              |
              v
   final time-step hidden state
              |
              v
          Dropout
              |
              v
      Linear(H -> 2 logits)
              |
              v
Output: class 0 non-seizure or class 1 seizure
```

The model outputs two logits: one for non-seizure and one for seizure.
`CrossEntropyLoss` is used because the binary target is represented as a
two-class categorical output.

---

## Experiment Configurations

The assignment requires 10 different RNN parameter combinations. The binary
script compares hidden size, recurrent depth, dropout, learning rate, batch
size, optimizer, activation function, epoch count, and sequence length.

| # | Hidden | Layers | Dropout | LR | Batch | Optimizer | Activation | Seq. Length | Epochs | Purpose |
|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| 1 | 8 | 1 | 0.0 | 0.001 | 128 | Adam | tanh | 45 | 8 | Small baseline, short sequence |
| 2 | 16 | 1 | 0.0 | 0.001 | 128 | Adam | tanh | 45 | 8 | More units, short sequence |
| 3 | 32 | 1 | 0.0 | 0.001 | 128 | Adam | tanh | 45 | 8 | Larger hidden size |
| 4 | 16 | 1 | 0.2 | 0.001 | 128 | Adam | tanh | 45 | 10 | Light dropout |
| 5 | 16 | 1 | 0.4 | 0.001 | 128 | Adam | tanh | 45 | 10 | Heavier dropout |
| 6 | 16 | 1 | 0.2 | 0.0005 | 128 | Adam | tanh | 89 | 12 | Longer sequence, lower LR |
| 7 | 32 | 1 | 0.2 | 0.0005 | 128 | Adam | tanh | 89 | 12 | More units, longer sequence |
| 8 | 32 | 1 | 0.2 | 0.0001 | 64 | Adam | tanh | 178 | 15 | Full sequence, low LR |
| 9 | 16 | 1 | 0.2 | 0.001 | 128 | RMSprop | tanh | 45 | 10 | Optimizer comparison |
| 10 | 32 | 2 | 0.2 | 0.0005 | 128 | RMSprop | ReLU | 89 | 12 | Two-layer ReLU comparison |

---

## Evaluation Metrics

The script reports metrics on both the training and test sets for every
configuration.

| Metric | Meaning |
|---|---|
| Accuracy | Overall proportion of correctly classified EEG segments |
| Sensitivity | Seizure recall: TP / (TP + FN) |
| Specificity | Non-seizure recall: TN / (TN + FP) |
| F1-score | Harmonic mean of seizure precision and seizure recall |
| Log loss | Cross-entropy over predicted class probabilities |

For this clinical framing, sensitivity is especially important because a false
negative means missing seizure activity.

---

## Result Summary

Full experiment results are stored in `binary_results.json`.

The best configuration by test F1-score was Experiment 3:

| Metric | Test value |
|---|---:|
| Accuracy | 0.9446 |
| Sensitivity | 0.9848 |
| Specificity | 0.9043 |
| F1-score | 0.9467 |
| Log loss | 0.1570 |

Experiment 3 used:

```text
hidden_size = 32
num_layers = 1
dropout = 0.0
learning_rate = 0.001
batch_size = 128
optimizer = Adam
activation = tanh
sequence_length = 45
epochs = 8
```

This configuration detected nearly all seizure examples in the held-out test
set while maintaining strong overall accuracy.

---

## Output Files

| File | Purpose |
|---|---|
| `rnn_eeg_binary.py` | Primary binary EEG seizure-detection implementation |
| `binary_results.json` | Full results for the 10 binary RNN experiments |
| `binary_results_quick.json` | Quick-mode verification output |
| `rnn_ecg.py` | Earlier 5-class RNN attempt; retained for reference |
| `results.json` | Earlier 5-class result file |
| `Epileptic Seizure Recognition.csv` | Dataset used by both scripts |
| `Rucinski_Assignment3.docx` | Modifiable report draft, if used |

---

## Suggested Submission Contents

The final submission can include:

```text
Rucinski_Assignment3.zip
├── rnn_eeg_binary.py
├── binary_results.json
├── Epileptic Seizure Recognition.csv
└── Rucinski_Assignment3.pdf
```

If submitting the modifiable report as well, include:

```text
Rucinski_Assignment3.docx
```

The report should explain that the binary formulation was chosen because
seizure vs. non-seizure is the clinically relevant detection task, and because
the original 5-class vanilla RNN formulation was less accurate and less aligned
with the monitoring objective.
