# Protein Secondary Structure Prediction (Q8 + Q3)

Per-residue protein secondary structure prediction from raw amino-acid sequences, framed as a sequence-labeling task. Two architectures are compared: a **Bidirectional RNN** baseline and a **hierarchical CNN–BiLSTM** with a Q3→Q8 cascade. Trained end-to-end with **PyTorch Lightning**, tracked with **TrackIO**, and submitted as an inference-only Kaggle notebook.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch Lightning" src="https://img.shields.io/badge/PyTorch%20Lightning-792EE5?logo=lightning&logoColor=white">
  <img alt="Trackio" src="https://img.shields.io/badge/Tracking-Trackio-FF6F00">
  <img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-score%200.470-20BEFF?logo=kaggle&logoColor=white">
</p>

> **Course:** Deep Learning & Generative AI — NPPE 2  ·  **Author:** Ishank Gupta

---

## Overview

Proteins fold into secondary structures (helices, strands, coils) that determine their function. Given a protein as a string of amino-acid residues, the model predicts a structural label for **every** residue. Two label schemes are predicted jointly:

- **Q8** (8-state): `H G I E B T S C` — the fine-grained DSSP alphabet
- **Q3** (3-state): `H E C` — the coarse grouping derived from Q8

Both models use **only the raw amino-acid sequence** — no PSSM, MSA, or other evolutionary/structural features. Evaluation is by token-level F1 on the predicted labels.

## Results

| Model | Architecture | Best Val Loss | Epochs |
|------|---------------|:-------------:|:------:|
| BiRNN-256 | Embedding + Bidirectional RNN | 1.42 | 15 |
| **CNN–BiLSTM** | **CNN + BiLSTM + Q3→Q8 cascade** | **1.08** | 18 |

**Kaggle submission score:** `0.470` (token-level F1, CNN–BiLSTM predictions).

**Key observations from the TrackIO curves:**
- The BiRNN's training loss plateaus (~1.85–2.0) — a vanilla RNN lacks the capacity to fit further.
- The CNN–BiLSTM drives training loss down to ~1.1, but its validation loss bottoms out early and then climbs (overfitting in later epochs).
- Best-checkpoint selection on `val_loss` (`save_top_k=1`) captures the early minimum (1.08) rather than the degraded final weights — that checkpoint is what's used at inference.

## Architectures

### Model 1 — Bidirectional RNN (baseline)

A deliberately simple recurrent reference point.

```
Input residues (B × L)
      ↓
Embedding (21 → 256)
      ↓
Bidirectional RNN  (hidden = 256, 1 layer)  →  (B × L × 512)
      ↓
   ┌──────────────┴──────────────┐
   ↓                             ↓
 Q8 head                       Q3 head
 Linear(512 → 8)               Linear(512 → 3)
```

### Model 2 — Hierarchical CNN–BiLSTM (main model)

Multi-scale convolutions capture local motifs; a 2-layer BiLSTM models long-range dependencies; the head first predicts Q3 and feeds its probabilities into the Q8 prediction (coarse-to-fine prior).

```
Input residues (B × L)
      ↓
Embedding (21 → 256) → transpose → (B × 256 × L)
      ↓
Multi-scale Conv1d (parallel, same padding):
      Conv(k=3) | Conv(k=5) | Conv(k=7)   each 256 → 256, ReLU
      ↓  concat → (B × 768 × L) → transpose → (B × L × 768)
      ↓
BiLSTM (input 768, hidden 256, 2 layers, dropout 0.3, bidirectional) → (B × L × 512)
      ↓
   ┌──────────────┴───────────────────────────┐
   ↓                                          ↓
 Q3 head                              Q3 softmax probs (3)
 Linear(512 → 3)                              ↓
   ↓                          concat [BiLSTM 512 ⊕ Q3 probs 3] = 515
 Q3 logits                                    ↓
                                       Q8 head: Linear(515 → 8)
```

**Loss (both models):** combined cross-entropy, summed over the two label spaces, with padding masked out.

```
L_total = CE(Q8_logits, Q8_labels) + CE(Q3_logits, Q3_labels)
          # CrossEntropy with ignore_index = -1  (equal 1:1 weighting)
```

## Dataset & Preprocessing

| Setting | Value |
|---|---|
| Amino-acid vocabulary | 21 tokens — `ACDEFGHIKLMNPQRSTVWY` + sentinel `*` |
| Q8 classes | 8 (`H G I E B T S C`) |
| Q3 classes | 3 (`H E C`) |
| Train / validation split | 90% / 10% (random, seed = 42) |
| Batch size | 32 |
| Label padding value | `-1` (ignored in loss) |
| External features | None (raw sequence only) |

Sequences are integer-encoded, embedded, and padded per batch with `pad_sequence`. Labels are padded with `-1` so `CrossEntropyLoss(ignore_index=-1)` masks pad positions out of the loss.

## Repository Structure

```
.
├── README.md
├── nppe2-rnn-cnn-bilstm.ipynb     # main notebook: models, training, inference
├── report/
│   └── Protein_SS_Prediction_Writeup.docx
├── submission.csv                 # generated predictions (id, sst8, sst3)
└── requirements.txt
```

> Adjust paths/filenames to match your repo. The notebook is self-contained: it defines both models, trains them, logs to TrackIO, uploads checkpoints to kagglehub, and runs inference.

## Setup

```bash
git clone https://github.com/<your-username>/protein-ss-prediction.git
cd protein-ss-prediction

python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

**requirements.txt**

```
torch
pytorch-lightning
torchmetrics
trackio
kagglehub
huggingface_hub
pandas
numpy
```

## Usage

The project was developed on Kaggle (GPU T4 × 2). The dataset (`train.csv`, `test.csv`) comes from the NPPE-2 competition input.

**Training** (BiRNN baseline and CNN–BiLSTM):

```python
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

dm = ProteinDataModule(batch_size=32)

ckpt = ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1,
                       dirpath="cnn_bilstm_ckpt", filename="cnn-bilstm-best")

model = CNNBiLSTMHierarchical(hidden=256, lr=3e-4)
trainer = Trainer(max_epochs=18, accelerator="gpu", devices=1, callbacks=[ckpt])
trainer.fit(model, dm)
```

**Inference** (loads the best CNN–BiLSTM checkpoint, writes `submission.csv`):

```python
model = CNNBiLSTMHierarchical.load_from_checkpoint("cnn-bilstm-best.ckpt", map_location="cpu").eval()
# encode test sequences → model(x) → argmax over Q8/Q3 → decode to strings
# submission columns: id, sst8, sst3
```

> Submission is **inference-only**: checkpoints are loaded from kagglehub, with no retraining at submit time.

## Experiment Tracking & Reproducibility

- **Framework:** PyTorch Lightning (`LightningModule` with shared train/validation steps).
- **Tracking:** TrackIO logs `train_loss` and `val_loss` per step to a public Hugging Face Space.
- **Runs:** `birnn-baseline` (group `birnn`) and `cnn-bilstm` (group `bilstm`) under project `25-t3-nppe2`.
- **Checkpoints:** best models pushed to kagglehub and reloaded for inference.
- **Seed:** fixed `random_state=42` for the train/validation split.
- **Hardware:** Kaggle GPU node, NVIDIA T4 × 2.

## Links

| Resource | Location |
|---|---|
| Kaggle notebook | `kaggle.com/code/ishankgpt02/nppe2-rnn-cnn-bilstm` |
| TrackIO dashboard (HF Space) | `IshankGupta/dlgenai-nppe` |
| Metrics dataset (HF) | `IshankGupta/dlgenai-nppe-dataset` |
| BiRNN checkpoint | `ishankgpt02/nppe2-protein-ss-2-ishank/pytorch/birnn-baseline` |
| CNN–BiLSTM checkpoint | `ishankgpt02/nppe2-protein-ss-2-ishank/pytorch/cnn-bilstm` |

## Possible Improvements

- Add attention / a small Transformer encoder on top of the BiLSTM for global context.
- Incorporate pretrained protein language-model embeddings (e.g. ESM) or evolutionary profiles.
- Add learning-rate scheduling, weight decay, gradient clipping, and early stopping.
- Report per-class and token-level F1 during validation, not just loss.

## Acknowledgements

Built for the **Deep Learning & Generative AI (NPPE-2)** assignment. Thanks to the course staff for the dataset and competition setup.

## License

Released under the MIT License — see `LICENSE` for details. *(Add a `LICENSE` file or change this line if you prefer another license.)*
