# Program 4 – Multi-Kernel 1D CNN for AG News Text Classification

**Task:** Build a multi-kernel 1D CNN for AG News text classification and compare it with a mean-pooled embedding baseline. Implement one student-designed extension, such as character–word feature fusion, gated convolution, or robustness to spelling errors. Evaluate the contribution of the extension through an ablation.

**Notebook:** [`program4.ipynb`](program4.ipynb) (all outputs included)
**Framework:** PyTorch (CPU) · **Data:** AG News from Hugging Face (`fancyzhx/ag_news`) – balanced 30,000 train / 4,000 val / 7,600 test

## Extension: character–word feature fusion with word dropout
- A character CNN turns each word's spelling into a 64-d vector, concatenated with its 128-d word embedding before the multi-kernel CNN.
- Word dropout (10 % of words → `<unk>` during training) forces the model to use spelling when a word is unknown.
- Evaluated on the clean test set and on test sets with random typos (p = 0.1, 0.2, 0.3).

## Results (test accuracy)
| Model | Clean | Typos p = 0.3 |
|---|---|---|
| Mean-embedding baseline | 0.894 | 0.863 |
| Multi-kernel word CNN | 0.878 | 0.846 |
| Char-only CNN | 0.825 | 0.807 |
| Word + Char fusion | 0.878 | 0.841 |
| **Fusion + word dropout (full)** | **0.880** | **0.856** |

**Ablation:** removing word dropout costs 1.5 points on noisy text, removing the character branch 0.9 points, removing the word branch 5.5 points on clean text.

## How to run
```bash
pip install -r ../requirements.txt
```
Open `program4.ipynb` and run all cells (AG News downloads automatically; total CPU training time ≈ 30 min).