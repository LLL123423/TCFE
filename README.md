# TCFE: Temperature-Controlled Feature Enhancement for Multimedia Recommendation

<div align="center">
  <img src="image/logo.png" alt="Logo" width="400" height="100">
</div>

## Introduction

This is the PyTorch implementation for TCFE, a temperature-controlled feature enhancement framework for multimedia recommendation. TCFE extends MGCN (MM 2023) with:

- **TDA (Token-wise Decoupled Attention)**: Decouples multimodal features into modality-specific and shared tokens with learnable temperature parameters.
- **DBO (Diffusion-Behavior Optimizer)**: A diffusion-based denoising module combined with behavior-guided gating to purify multimodal features.
- **Multi-View Graph Propagation**: Leverages user-item interactions across modalities for robust representation learning.

> Built upon: *Penghang Yu, Zhiyi Tan, Guanming Lu, Bing-Kun Bao (2023). Multi-View Graph Convolutional Network for Multimedia Recommendation, ACM MM 2023.* [[Paper]](https://arxiv.org/abs/2308.03588) [[Code]](https://github.com/demonph10/MGCN)

## Environment Requirements

- Python >= 3.8
- PyTorch >= 1.12
- See [requirements.txt](requirements.txt) for full dependencies.

Quick install:

```
pip install -r requirements.txt
```

## Dataset

We provide three processed datasets: **Baby**, **Sports**, and **Clothing**.

Download from Google Drive: [Baby/Sports/Clothing](https://drive.google.com/file/d/1tpP-IQtUubSlVvYpkA61bffPKkhvT62T/view?usp=drive_link)

Place the downloaded data files into the `data/` directory:
```
data/
├── baby/
│   ├── baby.inter
│   ├── image_feat.npy
│   ├── text_feat.npy
│   └── image_adj_10_True.pt
├── clothing/
│   ├── clothing.inter
│   ├── image_feat.npy
│   └── text_feat.npy
└── sports/
    ├── sports.inter
    ├── image_feat.npy
    └── text_feat.npy
```

## Training

Train TCFE on a specific dataset:

```
cd src
python main.py --model TCFE --dataset baby
```

Available datasets: `baby`, `clothing`, `sports`.

## Model Configuration

Key hyperparameters are configured in:
- `src/configs/overall.yaml` — General training settings
- `src/configs/model/TCFE.yaml` — Model-specific hyperparameters (diffusion, temperature, attention, etc.)
- `src/configs/dataset/*.yaml` — Dataset-specific paths and fields

## Project Structure

```
├── data/                   # Dataset files (download separately)
├── image/                  # Figures for README
├── src/
│   ├── main.py             # Entry point
│   ├── models/             # Model implementations
│   │   └── tcfe.py         # TCFE model (TDA + DBO + Graph Propagation)
│   ├── common/             # Base trainer and recommender classes
│   ├── utils/              # Data loading, evaluation, logging utilities
│   └── configs/            # YAML configuration files
├── requirements.txt
└── README.md
```
