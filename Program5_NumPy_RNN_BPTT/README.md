# Program 5 – Basic RNN and Backpropagation Through Time in NumPy

**Task:** Implement a basic RNN and backpropagation through time using NumPy. Verify gradients numerically, visualize hidden-state evolution, and classify spoken digits using prepared MFCC sequences.

**Notebook:** [`program5.ipynb`](program5.ipynb) (all outputs included)
**Implementation:** NumPy only (PyTorch used only to cross-check gradients) · **Data:** [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) – 3,000 recordings, 6 speakers, digits 0–9

## Contents
| Part | Topic | Plots |
|---|---|---|
| 1 | MFCC extraction in NumPy → prepared sequences (`fsdd_mfcc.npz`) | `plots/01_…` |
| 2 | Many-to-one RNN, BPTT, Adam and gradient clipping in NumPy | – |
| 3 | Numerical gradient check, PyTorch cross-check, truncated-BPTT negative control | `plots/03_gradient_check.png` |
| 4 | Spoken-digit classification | `plots/04a_…`, `04b_…` |
| 5 | Hidden-state evolution, PCA trajectories, gradient flow through time | `plots/05a_…`, `05b_…`, `05c_…` |

## Key results
- Gradient check: relative errors 1e-11 – 3e-9; identical to PyTorch autograd (≤ 1.4e-16).
- Test accuracy: **83.7 %** (5,642 parameters, 44 s training on CPU).
- Gradients vanish ≈ 3 × 10⁷× over 40 steps at initialisation vs ≈ 18× after training.

## How to run
1. Clone the dataset next to this repository (outside it):
```bash
git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset.git
```
2. Open `program5.ipynb` and run all cells (or skip Part 1 and load the included `fsdd_mfcc.npz`).