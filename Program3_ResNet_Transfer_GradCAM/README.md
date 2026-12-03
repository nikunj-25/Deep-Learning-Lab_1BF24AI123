# Program 3 – Residual CNNs, Batch Normalization, Transfer Learning and Grad-CAM

**Task:** Implement residual connections and compare plain and residual CNNs. Apply data augmentation and batch normalization. Using a pretrained lightweight CNN, compare frozen feature extraction with partial fine-tuning on a CIFAR-10 subset. Visualize feature maps and Grad-CAM explanations.

**Notebook:** [`program3.ipynb`](program3.ipynb) (all outputs included)
**Framework:** PyTorch (CPU), torchvision · **Data:** balanced CIFAR-10 subset from Hugging Face (`uoft-cs/cifar10`) – 10,000 train / 2,000 val / 2,000 test

## Contents
| Part | Topic | Plots |
|---|---|---|
| 1 | Plain vs residual CNN (13 conv layers), + BatchNorm, + data augmentation | `plots/01a_…`, `01b_…`, `01c_…` |
| 2 | MobileNetV3-Small (ImageNet): frozen feature extraction vs partial fine-tuning | `plots/02_transfer_learning.png` |
| 3 | Feature-map visualisation (forward hooks) | `plots/03a_…`, `03b_…` |
| 4 | Grad-CAM from scratch (correct predictions and mistakes) | `plots/04a_…`, `04b_…` |

## Key results
| Model | Test accuracy |
|---|---|
| Plain CNN | 0.302 |
| Residual CNN | 0.500 |
| Residual + BN | 0.577 |
| Residual + BN + augmentation | 0.646 |
| MobileNetV3-Small – frozen | 0.826 |
| MobileNetV3-Small – partial fine-tuning | **0.872** |

## How to run
```bash
pip install -r ../requirements.txt
```
Open `program3.ipynb` and run all cells (CIFAR-10 and MobileNetV3 weights download automatically; total CPU time ≈ 15–25 min).