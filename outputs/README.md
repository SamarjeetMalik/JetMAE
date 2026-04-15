# Outputs / cached files directory

Place pre-computed cached outputs here to run the notebook without re-training:

```
outputs/
├── observables.npz          # 12 IRC-safe observables: train(700k,12), val(100k,12), test(200k,12)
├── mae_pretrained.pt        # MAE encoder weights after pre-training
├── clf_pretrained.pt        # JetClassifier fine-tuned from MAE init
├── clf_baseline.pt          # JetClassifier fine-tuned from random init
├── abl_clf_mr15.pt          # ablation: mask_ratio=0.15
├── abl_clf_mr30.pt          # ablation: mask_ratio=0.30
├── abl_clf_mr45.pt          # ablation: mask_ratio=0.45
├── shap/
│   └── shap_values.npy      # SHAP values array (5000 test examples × 12 features)
├── pysr_pretrained/
│   └── pareto_pretrained.csv
└── pysr_baseline/
    └── pareto_baseline.csv
```

These files will be made available via a persistent DOI link after de-anonymization.
