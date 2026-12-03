# Program 1 – Optimization & Regularization on Fashion-MNIST

**Task:** Demonstrate batch, stochastic and mini-batch gradient descent on a small dataset. Using an MLP on a subset of Fashion-MNIST, compare momentum-based and adaptive optimizers with constant and scheduled learning rates. Investigate overfitting, evaluate dropout, L2 regularization and data augmentation, apply early stopping, and compare plain and residual MLPs under controlled training conditions.

**Notebook:** [`program1.ipynb`](program1.ipynb) (all outputs included)
**Framework:** PyTorch (CPU) · **Data:** Fashion-MNIST subset – 5000 train / 1000 val / 2000 test

## Contents
| Part | Experiment | Plot |
|---|---|---|
| 2 | Batch vs Stochastic vs Mini-batch GD | `plots/02_gd_variants.png` |
| 3 | SGD, Momentum, Nesterov, RMSprop, Adam × constant / step / cosine LR | `plots/03a_…`, `03b_…`, `03c_…` |
| 4 | Overfitting (large vs small MLP) | `plots/04_overfitting.png` |
| 5 | Dropout, L2, data augmentation | `plots/05a_…`, `05b_…`, `05c_…` |
| 6 | Early stopping | `plots/06_early_stopping.png` |
| 7 | Plain vs Residual MLP + gradient flow | `plots/07a_…`, `07b_…` |

## Key results
- Mini-batch GD gives the best speed/accuracy trade-off; pure SGD diverges unless the learning rate is reduced.
- LR scheduling (step / cosine) improved every optimizer; best: RMSprop + cosine (val acc 0.869).
- Data augmentation was the most effective regulariser; early stopping halved test loss.
- Plain MLPs with 13+ hidden layers failed to train (vanishing gradients); residual MLPs trained normally at all depths.

## How to run
```bash
pip install -r ../requirements.txt
```
Open `program1.ipynb` and run all cells (Fashion-MNIST downloads automatically).