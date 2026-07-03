# ConVL: Interpretable Concept-Guided Vision-Language MIL for Survival Analysis in Whole Slide Images

---

## English Version

### 1. Introduction

Whole Slide Images (WSIs) pose significant challenges for survival modeling due to their complex tissue heterogeneity. While Multiple Instance Learning (MIL) shows promise, it lacks semantic transparency, failing to identify the underlying pathological concepts driving predictions. Moreover, although vision-language models introduce semantic priors, they rely on static text prompts that remain invariant during inference across all patients, failing to capture the morphological variations of phenotypes. To bridge this gap, we propose ConVL, a novel, interpretable concept-aware vision-language MIL framework that explicitly grounds survival prediction in human-understandable pathological knowledge.  ConVL introduces three novel mechanisms: (1) Instance Conditioned Prompt Learning, which dynamically adapts text-based concept prototypes to slide-specific visual contexts, enhancing robustness to tissue heterogeneity; (2) a Synergistic Dual-Stream Mechanism combining data-driven visual features with a knowledge-driven Concept Stream, utilizing Concept-Guided Cross Attention to quantify pathological attributes; and (3) a Distribution Alignment Loss that enforces consistency between the visual feature manifold and the concept-based prediction manifold.   We evaluate ConVL across nine real-world cancer cohorts from TCGA. ConVL not only achieves state-of-the-art survival prediction performance but also provides fine-grained, concept-driven interpretability.


### 2. Supported Datasets

ConVL is evaluated on nine TCGA cohorts: **BLCA**, **BRCA**, **CO&RE**, **LUSC**, **KIRC**, **SKCM**, **LIHC**, **SARC**, and **UCEC**.

### 3. Environment & Installation

1. **Python**: 3.8+ recommended (3.10 tested).

2. **Create environment**:

```bash
conda create -n convl python=3.10 -y
conda activate convl
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

Core libraries: `torch`, `torchvision`, `pytorch-lightning`, `numpy`, `sksurv`, `scikit-learn`, etc.

4. **CONCH checkpoint**: Set the environment variable `CONCH_CKPT_PATH` to the path of the CONCH `pytorch_model.bin` file.

### 4. Data & Pre-extracted Features

This repository assumes **pre-extracted WSI features** are available. Data paths are configured in YAML config files via `Data.data_high_dir`, `Data.data_low_dir`, `Data.label_dir`, etc. Modify these fields to match your local data layout.

Feature extraction follows CONCH: 448×448 patches at 20× magnification.

### 5. Configuration Files

Config files are located under `configs/`. The script searches in order:

1. The path passed as `--config`
2. `configs/<config_path>`

Example config path: `prog/BLCA/ConVL/ConVL.yaml`

### 6. How to Run

**Training**:

```bash
python train.py --stage='train' --config="configs/prog/BLCA/ConVL/ConVL.yaml" --gpus=0 --fold=0  --seed=1024
```

**Testing**:

```bash
python train.py --stage='test' --config="configs/prog/BLCA/ConVL/ConVL.yaml" --gpus=0 --fold=0  --seed=1024
```

### 7. Implementation Details

- **Cross-validation**: 4-fold (60% train, 15% val, 25% test per fold)
- **Training**: 200 epochs, batch size 1, learning rate 2e-4, Ranger optimizer
- **Early stopping**: Patience 8 based on validation loss
- **Survival risk bins** \(N_{cls}\): 4
- **Alignment weight** \(\beta\): 0.1
- **Prompt length** \(L\): 16

### 8. Directory Structure

- `train.py`: Main entry for training and testing
- `configs/`: YAML configuration files
- `models/`: Model definitions (e.g., `CoProSurv` in `models/CoProSurv/`)
- `datasets/`: Data loading and interfaces
- `losses/`, `optimizers/`: Loss functions and optimizers
- `text_prompt/`: Concept descriptions per dataset

