# Two-stage Multimodal Feature Enhancement for Multimodal Recommendation

Implementation of **TMFE**, a two-stage framework for multimodal recommendation.

TMFE combines diffusion-based feature refinement with behavior-guided alignment before graph propagation. A Temperature-guided Dimension-wise Attention module further regulates visual-specific, textual-specific, and common representations for multimodal fusion.

## Framework

![TMFE framework](assets/framework.png)

The framework integrates a Diffusion-Behavior Optimizer, multi-view graph propagation, and Temperature-guided Dimension-wise Attention.

## Main Results

Results are reported in terms of Recall and NDCG at K = 10 and 20. Bold values indicate the best results in each column.

### Baby

| Model | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 |
| :--- | ---: | ---: | ---: | ---: |
| LightGCN | 0.0479 | 0.0753 | 0.0257 | 0.0328 |
| LayerGCN | 0.0516 | 0.0830 | 0.0275 | 0.0355 |
| VBPR | 0.0423 | 0.0662 | 0.0223 | 0.0284 |
| GRCN | 0.0527 | 0.0847 | 0.0288 | 0.0370 |
| BM3 | 0.0538 | 0.0875 | 0.0284 | 0.0371 |
| CMDL | 0.0484 | 0.0754 | 0.0265 | 0.0335 |
| DiffMM | 0.0587 | 0.0933 | 0.0313 | 0.0402 |
| MGCN | 0.0607 | 0.0949 | 0.0327 | 0.0415 |
| **TMFE** | **0.0623** | **0.0965** | **0.0346** | **0.0434** |

### Clothing

| Model | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 |
| :--- | ---: | ---: | ---: | ---: |
| LightGCN | 0.0361 | 0.0544 | 0.0197 | 0.0243 |
| LayerGCN | 0.0365 | 0.0552 | 0.0201 | 0.0248 |
| VBPR | 0.0280 | 0.0410 | 0.0157 | 0.0190 |
| GRCN | 0.0426 | 0.0665 | 0.0223 | 0.0283 |
| BM3 | 0.0427 | 0.0627 | 0.0231 | 0.0282 |
| CMDL | 0.0389 | 0.0600 | 0.0209 | 0.0263 |
| DiffMM | 0.0516 | 0.0777 | 0.0278 | 0.0344 |
| MGCN | 0.0651 | 0.0964 | 0.0357 | 0.0437 |
| **TMFE** | **0.0669** | **0.0983** | **0.0364** | **0.0444** |

### Health

| Model | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 |
| :--- | ---: | ---: | ---: | ---: |
| LightGCN | 0.0686 | 0.0940 | 0.0402 | 0.0470 |
| LayerGCN | 0.0704 | 0.0988 | 0.0412 | 0.0486 |
| VBPR | 0.0639 | 0.0899 | 0.0364 | 0.0433 |
| GRCN | 0.0729 | 0.1022 | 0.0426 | 0.0503 |
| BM3 | 0.0662 | 0.0938 | 0.0381 | 0.0453 |
| CMDL | 0.0761 | 0.1040 | 0.0446 | 0.0519 |
| DiffMM | 0.0761 | 0.1077 | 0.0440 | 0.0524 |
| MGCN | 0.0909 | 0.1267 | 0.0525 | 0.0618 |
| **TMFE** | **0.0926** | **0.1285** | **0.0535** | **0.0629** |

## Installation

Clone the repository and install the dependencies listed in `requirements.txt`:

```bash
git clone https://github.com/LLL123423/TMFE.git
cd TMFE
pip install -r requirements.txt
```

The current implementation uses CUDA for graph operations and requires a CUDA-enabled PyTorch installation and an NVIDIA GPU.

## Data Preparation

Download the processed Baby, Clothing, and Health datasets from [Google Drive](https://drive.google.com/file/d/10qCCOAihSDPCA5KwGqs9aHqkguGhtUaZ/view).

Extract `TMFE-datasets.7z` and place the datasets under the `data/` directory:

```text
TMFE/
├── data/
│   ├── baby/
│   ├── clothing/
│   └── health/
└── src/
```

## Training

Run the following commands from the `src` directory:

```bash
cd src
```

**Baby**

```bash
python main.py --model TMFE --dataset baby
```

**Clothing**

```bash
python main.py --model TMFE --dataset clothing
```

**Health**

```bash
python main.py --model TMFE --dataset health
```

Model settings are defined in `src/configs/model/TMFE.yaml`; dataset settings are defined in `src/configs/dataset/`.


## Acknowledgements

Our implementation builds upon [MMRec](https://github.com/enoche/MMRec). We thank the authors for making their code publicly available.
