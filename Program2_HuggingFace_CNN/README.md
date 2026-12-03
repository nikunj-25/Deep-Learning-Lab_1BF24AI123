# Program 2 – Hugging Face Hub, NumPy Convolution & Pooling, CNN on CIFAR-10

**Task:** Introduce the Hugging Face Hub, dataset loading, and model cards. Implement convolution and max-pooling using NumPy. Explore kernel size, stride, and padding, and build a basic CNN for CIFAR-10 classification.

**Notebook:** [`program2.ipynb`](program2.ipynb) (all outputs included)
**Framework:** PyTorch (CPU), NumPy, Hugging Face `datasets` / `huggingface_hub` · **Data:** CIFAR-10 (`uoft-cs/cifar10`)

## Contents
| Part | Topic | Plots |
|---|---|---|
| 1 | Hugging Face Hub search, `load_dataset`, dataset & model cards | `plots/01_cifar10_samples.png` |
| 2 | Convolution & max-pooling in NumPy (verified against PyTorch) | `plots/02_numpy_conv_pool.png` |
| 3 | Kernel size, stride and padding | `plots/03_kernel_stride_padding.png` |
| 4 | Basic CNN on CIFAR-10 | `plots/04a_…` to `plots/04e_…` |

## Key results
- NumPy conv2d / maxpool2d match PyTorch to ~1e-15.
- Output size always matched ⌊(H + 2P − K)/S⌋ + 1.
- Basic CNN (3 conv blocks, 620K params, 15 epochs): **80.05 % test accuracy**; main confusion cat ↔ dog.

## How to run
```bash
pip install -r ../requirements.txt
```
Open `program2.ipynb` and run all cells (CIFAR-10 downloads from the Hugging Face Hub automatically; CNN training takes ~10–25 min on CPU).