# Data directory

Place the Pythia8 QG Jets dataset files here:

```
data/
├── QG_jets.npz
├── QG_jets_1.npz
├── ...
└── QG_jets_10.npz
```

**Download:** https://zenodo.org/record/3164691  
(This is a public dataset — datasets track is single-blind, so linking is permitted.)

Each `.npz` contains:
- `X`: `(N, 128, 4)` float32 — constituents with columns `(pT, η, φ, pdg_id)`
- `y`: `(N,)` int — 1 = quark jet, 0 = gluon jet
