# MAE-Pretrained Transformer for Quark/Gluon Jet Tagging

https://datascience.stanford.edu/events/center-decoding-universe/c4du-annual-conference/2026-conference-physics-and-ai-pai26

Code for the PAI26 submission:  
**"Observable-Space Masked Autoencoder Pre-training for Quark/Gluon Jet Tagging"**

> **Double-blind review** — this repository has been anonymized for submission.  
> To browse it without exposing the GitHub account, use [Anonymous GitHub](https://anonymous.4open.science/).

---

## Summary

We apply Masked Autoencoder (MAE) pre-training in the space of 12 IRC-safe jet observables computed from the [Pythia8 QG Jets dataset](https://zenodo.org/record/3164691) (datasets track: single-blind, dataset link is public). The MAE reconstructs randomly masked observables, and the pre-trained encoder is fine-tuned for binary quark/gluon classification.

**Key results (test set, 200k jets):**

| Model | AUC | ε_S @ 1/ε_B=10 |
|---|---|---|
| Single observable (mult) | 0.8409 | 0.00405 |
| BDT on 12 observables | 0.8719 | 0.00371 |
| Transformer — no pretrain | 0.8731 | 0.00361 |
| **MAE-pretrained (ours)** | **0.8769** | **0.00350** |
| Symbolic PySR (pretrained) | 0.8409 | — |

Pre-training yields **+0.38% AUC** over random initialization. SHAP analysis identifies constituent multiplicity as the dominant discriminator (consistent with QCD color-factor difference C_A=3 vs C_F=4/3). PySR symbolic regression recovers **95.9%** of neural AUC from a single closed-form expression in multiplicity.

---

## Repository layout

```
.
├── notebook/
│   └── PAI26_submission.ipynb   # complete submission notebook (Colab-compatible)
├── src/
│   ├── models.py                # TokenEmbedder, ObservableMAE, JetClassifier
│   ├── observables.py           # IRC-safe observable computation from raw jets
│   └── utils.py                 # evaluation helpers, Lorentz boost, PySR utils
├── data/                        # place QG_jets*.npz here (see Data section)
├── outputs/                     # place cached .pt / .npz / .csv files here
└── requirements.txt
```

---

## Data

The Pythia8 QG Jets dataset is publicly available on Zenodo (datasets track — single-blind):  
**<https://zenodo.org/record/3164691>**

Download `QG_jets.npz` and optionally `QG_jets_1.npz` … `QG_jets_10.npz` into `data/`.

Each `.npz` contains:
- `X`: `(N, 128, 4)` float32 — up to 128 constituents per jet, columns = `(pT, η, φ, pdg_id)`
- `y`: `(N,)` int — 1 = quark, 0 = gluon

---

## Cached outputs

The notebook is designed to **load pre-computed cached files** from `outputs/` to avoid re-running multi-hour training. Required files:

```
outputs/
├── observables.npz          # pre-computed 12 IRC-safe observables (train/val/test)
├── mae_pretrained.pt        # pre-trained MAE encoder weights
├── clf_pretrained.pt        # fine-tuned classifier (MAE init)
├── clf_baseline.pt          # fine-tuned classifier (random init)
├── abl_clf_mr15.pt          # ablation: mask ratio 0.15
├── abl_clf_mr30.pt          # ablation: mask ratio 0.30
├── abl_clf_mr45.pt          # ablation: mask ratio 0.45
├── shap/
│   └── shap_values.npy      # SHAP values (5000 test examples)
├── pysr_pretrained/
│   └── pareto_pretrained.csv
└── pysr_baseline/
    └── pareto_baseline.csv
```

These files will be made available via a DOI link upon de-anonymization.

---

## Running the notebook

### On Google Colab (recommended — requires GPU T4 or better)

1. Upload the notebook to Colab.
2. Mount your Drive: add a Colab Drive mount cell before cell 2 (see Colab docs).
3. Set `DATA_DIR` and `OUTPUT_DIR` to your Drive paths in cell 2.
4. Runtime → Change runtime type → **GPU T4**.
5. Run all cells (~30 min with cached outputs).

### Locally

```bash
pip install -r requirements.txt
jupyter notebook notebook/PAI26_submission.ipynb
```

Edit `DATA_DIR` / `OUTPUT_DIR` in cell 2 to point to your local paths.

---

## Requirements

See `requirements.txt`. Core dependencies: PyTorch ≥ 2.0, scikit-learn, SHAP, PySR, matplotlib, pandas, numpy.

---

## Model architecture

- **TokenEmbedder**: projects each scalar observable to a `d`-dimensional token; adds a learned type embedding per observable index; prepends a `[CLS]` token.
- **ObservableMAE**: randomly masks `mask_ratio` of observable tokens, reconstructs masked values via a 6-layer Transformer encoder + linear decoder head.
- **JetClassifier**: reuses the pre-trained encoder; classifies via the `[CLS]` representation through a 2-layer MLP head with dropout.

Hyperparameters: `d=128, heads=8, layers=6, dropout=0.10, mask_ratio=0.30`, pre-trained for warm-up+cosine schedule with `lr=3e-4`, fine-tuned at `lr=5e-5` with 5 frozen-encoder epochs then full unfreeze.
