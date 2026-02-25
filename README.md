# ConVL: Interpretable Concept-Guided Vision-Language MIL for Survival Analysis in Whole Slide Images

**Language / 语言**: [English](#english-version) | [中文](#中文说明)

---

## English Version

### 1. Introduction

Whole Slide Images (WSIs) pose significant challenges for survival modeling due to their complex tissue heterogeneity. While Multiple Instance Learning (MIL) shows promise, it lacks semantic transparency, failing to identify the underlying pathological concepts driving predictions. Moreover, although vision-language models introduce semantic priors, they rely on static text prompts that remain invariant during inference across all patients, failing to capture the morphological variations of phenotypes. To bridge this gap, we propose ConVL, a novel, interpretable concept-aware vision-language MIL framework that explicitly grounds survival prediction in human-understandable pathological knowledge.  ConVL introduces three novel mechanisms: (1) Instance Conditioned Prompt Learning, which dynamically adapts text-based concept prototypes to slide-specific visual contexts, enhancing robustness to tissue heterogeneity; (2) a Synergistic Dual-Stream Mechanism combining data-driven visual features with a knowledge-driven Concept Stream, utilizing Concept-Guided Cross Attention to quantify pathological attributes; and (3) a Distribution Alignment Loss that enforces consistency between the visual feature manifold and the concept-based prediction manifold.   We evaluate ConVL across nine real-world cancer cohorts from TCGA. ConVL not only achieves state-of-the-art survival prediction performance but also provides fine-grained, concept-driven interpretability.
### 2. Method Overview

- **WSI Preprocessing**: Patches are extracted at 20× magnification using a pre-trained pathology-specific VLM (e.g., CONCH). Each patch is represented as a d-dimensional feature embedding.
- **Concept Construction**: A Large Language Model is prompted with domain-specific inquiries to yield pathological concepts (e.g., "solid sheets of tumor cells") describing critical histological evidence.
- **Instance Conditioned Prompt Learning**: Generates patient-specific context offsets to adaptively refine concept prototypes against tissue heterogeneity.
- **Dual-Stream Architecture**: The Visual Stream aggregates patch features with concept-guided attention; the Concept Stream interprets the WSI by concept prevalence.
- **Distribution Alignment Loss**: Minimizes symmetric KL divergence between visual and concept branch predictions for cross-modal consistency.

### 3. Supported Datasets

ConVL is evaluated on nine TCGA cohorts: **BLCA**, **BRCA**, **CO&RE**, **LUSC**, **KIRC**, **SKCM**, **LIHC**, **SARC**, and **UCEC**.

### 4. Environment & Installation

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

### 5. Data & Pre-extracted Features

This repository assumes **pre-extracted WSI features** are available. Data paths are configured in YAML config files via `Data.data_high_dir`, `Data.data_low_dir`, `Data.label_dir`, etc. Modify these fields to match your local data layout.

Feature extraction follows CONCH: 448×448 patches at 20× magnification.

### 6. Configuration Files

Config files are located under `configs/`. The script searches in order:

1. The path passed as `--config`
2. `configs/<config_path>`

Example config path: `prog/BLCA/ConVL/ConVL.yaml`

### 7. How to Run

**Training**:

```bash
python train.py --stage='train' --config="configs/prog/BLCA/ConVL/ConVL.yaml" --gpus=0 --fold=0  --seed=1024
```

**Testing**:

```bash
python train.py --stage='test' --config="configs/prog/BLCA/ConVL/ConVL.yaml" --gpus=0 --fold=0  --seed=1024
```

### 8. Implementation Details

- **Cross-validation**: 4-fold (60% train, 15% val, 25% test per fold)
- **Training**: 200 epochs, batch size 1, learning rate 2e-4, Ranger optimizer
- **Early stopping**: Patience 8 based on validation loss
- **Survival risk bins** \(N_{cls}\): 4
- **Alignment weight** \(\beta\): 0.1
- **Prompt length** \(L\): 16

### 9. Directory Structure

- `train.py`: Main entry for training and testing
- `configs/`: YAML configuration files
- `models/`: Model definitions (e.g., `CoProSurv` in `models/CoProSurv/`)
- `datasets/`: Data loading and interfaces
- `losses/`, `optimizers/`: Loss functions and optimizers
- `text_prompt/`: Concept descriptions per dataset


```

---

## 中文说明

### 1. 项目简介

全切片图像（WSI）因其复杂的组织异质性，给生存建模带来了重大挑战。尽管多实例学习（MIL）显示出潜力，但其缺乏语义透明度，无法识别驱动预测的潜在病理学概念。此外，虽然视觉-语言模型引入了语义先验，但它们依赖于静态文本提示，这些提示在推理过程中对所有患者保持不变，无法捕捉表型的形态学变异。为弥补这一差距，我们提出了ConVL，一个新颖的、可解释的概念感知视觉-语言多实例学习框架，它将生存预测明确地建立在人类可理解的病理学知识之上。ConVL引入了三种新颖机制：（1）实例条件提示学习，动态调整基于文本的概念原型以适应切片特定的视觉上下文，增强对组织异质性的鲁棒性；（2）协同双流机制，将数据驱动的视觉特征与知识驱动的概念流相结合，利用概念引导的交叉注意力来量化病理学属性；（3）分布对齐损失，强制视觉特征流形与基于概念的预测流形之间的一致性。我们在来自TCGA的九个真实世界癌症队列上评估了ConVL。实验结果表明，ConVL不仅实现了最先进的生存预测性能，还提供了细粒度的、概念驱动的可解释性。

### 2. 方法概览

- **WSI 预处理**：在 20× 倍率下提取 patch，使用预训练病理视觉-语言模型（如 CONCH）提取 d 维特征。
- **概念构建**：通过大语言模型生成领域相关病理概念（如“实体肿瘤细胞片”）。
- **实例条件提示学习**：生成患者特异性上下文偏移，自适应细化概念原型。
- **双流架构**：视觉流聚合 patch 特征；概念流通过概念分布解释 WSI。
- **分布对齐损失**：最小化视觉分支与概念分支预测间的对称 KL 散度。

### 3. 支持数据集

在九个 TCGA 队列上评估：**BLCA**、**BRCA**、**CO&RE**、**LUSC**、**KIRC**、**SKCM**、**LIHC**、**SARC**、**UCEC**。

### 4. 环境与安装

1. **Python**：建议 3.8+（3.10）

2. **创建环境**：

```bash
conda create -n convl python=3.10 -y
conda activate convl
```

3. **安装依赖**：

```bash
pip install -r requirements.txt
```

4. **CONCH 模型**：设置环境变量 `CONCH_CKPT_PATH` 指向 `pytorch_model.bin` 路径。

### 5. 数据与特征

需预先提取 WSI 特征。在 YAML 配置中设置 `Data.data_high_dir`、`Data.data_low_dir`、`Data.label_dir` 等路径。

特征提取遵循 CONCH：20× 下 448×448 patch。

### 6. 配置文件

配置文件位于 `configs/`。示例：`prog/BLCA/ConVL/ConVL.yaml`。

### 7. 运行示例

**训练**：

```bash
python train.py --stage='train' --config="configs/prog/BLCA/ConVL/ConVL.yaml" --gpus=0 --fold=0  --seed=1024
```

**测试**：

```bash
python train.py --stage='test' --config="configs/prog/BLCA/ConVL/ConVL.yaml" --gpus=0 --fold=0  --seed=1024
```

### 8. 实现细节

- **交叉验证**：4 折（每折 60% 训练、15% 验证、25% 测试）
- **训练**：200 轮，batch size 1，学习率 2e-4，Ranger 优化器
- **早停**：验证损失 patience 8
- **生存风险区间数** \(N_{cls}\)：4
- **对齐权重** \(\beta\)：0.1
- **提示长度** \(L\)：16

### 9. 目录结构

- `train.py`：训练与测试主入口
- `configs/`：YAML 配置文件
- `models/`：模型定义（如 `models/CoProSurv/` 中的 CoProSurv）
- `datasets/`：数据加载与接口
- `losses/`、`optimizers/`：损失函数与优化器
- `text_prompt/`：各数据集概念描述

```
