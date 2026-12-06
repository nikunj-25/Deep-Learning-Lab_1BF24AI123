# Program 6 – SimpleRNN vs LSTM vs GRU, Vanishing/Exploding Gradients, Recurrent Sentiment Classifiers

**Task:** Compare SimpleRNN, LSTM, and GRU on a synthetic memory task. Investigate vanishing/exploding gradients and gradient clipping. Extend a sentiment classifier to stacked or bidirectional recurrent layers, with masking for padded sequences. Compare performance, parameter count, and training time.

**Notebook:** [`program6.ipynb`](program6.ipynb) (all outputs included)
**Framework:** PyTorch (CPU) · **Data:** synthetic remember-the-first-symbol sequences; Rotten Tomatoes reviews (Hugging Face `cornell-movie-review-data/rotten_tomatoes`)

## Contents
| Part | Topic | Plot |
|---|---|---|
| 1 | SimpleRNN vs LSTM vs GRU on a memory task (T = 10–100), effect of gate-bias initialisation | `plots/01_memory_task.png` |
| 2 | Gradient flow through time; training with/without gradient clipping | `plots/02a_…`, `plots/02b_…` |
| 3 | Sentiment LSTM: stacked, bidirectional, masking (packed sequences) vs no masking | `plots/03_sentiment_comparison.png` |

## Key results
| Memory task (final val acc) | T = 50 | T = 100 | Params |
|---|---|---|---|
| SimpleRNN | 1.000 | 0.234 | 5,384 |
| LSTM (gate bias 3) | 1.000 | 0.254 | 19,976 |
| GRU (gate bias 3) | 1.000 | **1.000** | 15,112 |

| Sentiment model | Test acc | Recurrent params | s / epoch |
|---|---|---|---|
| LSTM (1 layer, masked) | 0.757 | 42,496 | 5.9 |
| Stacked LSTM | 0.747 | 75,776 | 11.0 |
| BiLSTM | **0.758** | 84,992 | 11.9 |
| Stacked BiLSTM | 0.735 | 184,320 | 41.5 |
| LSTM, no masking (post-padding) | 0.510 | 42,496 | 5.6 |

- Gradient clipping: SGD on a SimpleRNN with large recurrent weights failed without clipping and with clip-norm 5, but reached 100 % with clip-norm 1.

## How to run
```bash
pip install -r ../requirements.txt
```
Open `program6.ipynb` and run all cells (total CPU time ≈ 20–25 min).