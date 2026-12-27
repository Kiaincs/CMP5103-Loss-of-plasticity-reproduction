# Loss of Plasticity: a small-scale reproduction

Course project for CMP5103 Artificial Intelligence, Bahçeşehir University, Fall 2026.

This repository reproduces one result of *Loss of Plasticity in Deep Continual Learning* (Dohare et al., Nature 2024): online accuracy over many tasks on Online Permuted MNIST, for normal backpropagation and continual backpropagation. It also adds one new experiment: what happens when each task shuffles only 10% or 50% of the pixels?

**Report page:** https://kiaincs.github.io/CMP5103-Loss-of-plasticity-reproduction/

## Files

| File | What it does |
| --- | --- |
| `src/backprop_runs.py` | Normal backpropagation: 3 shuffle amounts, 3 seeds, 100 tasks each |
| `src/cbp_runs.py` | Continual backpropagation: the same runs |
| `src/diagnostics.py` | Measures dead units, weight size and effective rank before each task |
| `src/make_figures.py` | Draws every figure and writes every number to `results/summary.csv` |
| `results/` | The accuracy of every task in every run |
| `docs/` | The report page |
| `01-explore_mnist.ipynb` | The Colab notebook where the project was developed and run |

## Run it

No GPU is needed. In a Google Colab notebook:

```
from google.colab import drive
drive.mount("/content/drive")

!git clone https://github.com/Kiaincs/CMP5103-Loss-of-plasticity-reproduction
%cd CMP5103-Loss-of-plasticity-reproduction
!python src/backprop_runs.py          # about 2.5 hours
!python src/cbp_runs.py               # about 5.5 hours
!python src/diagnostics.py backprop   # about 45 minutes
!python src/diagnostics.py cbp        # about 1 hour
```

The scripts save CSV files to the Google Drive folder `plasticity_results`. The files used in the report are already in `results/`. To redraw the figures and numbers from them:

```
python src/make_figures.py
```

Requirements are in `requirements.txt` and are already installed on Colab.
