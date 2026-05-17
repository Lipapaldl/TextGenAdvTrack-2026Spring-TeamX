# UCAS AISAD TEXT — AI-Generated Text Detection / AI生成文本检测

[English](#english) | [简体中文](#简体中文)

---

<a id="english"></a>

## English

Binary classification for detecting AI-generated text, developed for the **UCAS_AISAD_TEXT** competition.

**Task**: Given a `(prompt, text)` pair, predict whether the text is human-written (`1`) or machine-generated (`0`).

### Setup

```bash
# Python 3.10+ with conda
conda create -n gtd_env python=3.10
conda activate gtd_env
pip install transformers pandas numpy scikit-learn openpyxl datasets
pip install sentencepiece sacremoses  # optional, for back-translation
```

On Windows, always set `PYTHONIOENCODING=utf-8` to avoid GBK encoding errors:
```bash
set PYTHONIOENCODING=utf-8          # cmd
$env:PYTHONIOENCODING="utf-8"       # PowerShell
```

### Repository Structure

```
├── config.py                  # Shared config (paths, model, hyperparams)
├── prepare_data.py            # Stage 2: build train/dev from LLM-Multitudes + Wikipedia
├── download_human_text.py     # Download Wikipedia human-text for training
├── build_evasion_samples.py   # Stage 3: evasion attack sample generation
├── prediction.py              # Model inference → <team-name>.xlsx
├── evaluate.py                # Compute AUC/ACC/F1 against ground truth
├── utils/
│   └── model_utils.py         # adjust_prediction_score()
├── train.csv                  # Training set (10,421 samples)
├── dev.csv                    # Internal dev set (1,840 samples)
├── datasets/                  # LLM-Multitudes parquet files
├── UCAS_AISAD_TEXT-val.csv    # Official validation set
├── UCAS_AISAD_TEXT-val_label.csv  # Validation labels
├── UCAS_AISAD_TEXT-test1.csv  # Test set 1
└── UCAS_AISAD_TEXT-test2.csv  # Test set 2 (evasion attacks)
```

### Data Pipeline

#### Stage 1: Download Human Text

```bash
python download_human_text.py
```

Streams Wikipedia articles (`wikimedia/wikipedia`) for zh/en/ru via HuggingFace datasets. Outputs `human_text.csv` (~7,000 samples, label=1).

#### Stage 2: Build Training Data

```bash
python prepare_data.py --human-text-path human_text.csv --max-total 30000
```

- Loads LLM-Multitudes machine-text from `datasets/` (parquet files)
- Unifies fields to `(prompt, text, label)`, constructs prompts for prompt-less data
- Detects language via Unicode-range heuristic (no ML dependency, near-instant)
- Balanced sampling by language and label per `SAMPLING_TARGETS` in `config.py`
- Stratified train/dev split

#### Stage 3: Evasion Attack Samples

```bash
# Character/word-level perturbations (fast, no internet needed):
python build_evasion_samples.py --no-translate

# With back-translation (requires HF connection):
python build_evasion_samples.py --max-en-source 300
```

Perturbation strategies:

| Strategy | Languages | Description |
|----------|-----------|-------------|
| Typo injection | all | Keyboard-adjacent character replacement |
| Char swap/delete/insert | all | Random character-level noise |
| Punctuation noise | all | Add/remove/change punctuation |
| Space noise | all | Insert/remove whitespace |
| Word swap/delete | all | Adjacent word reorder, random omission |
| Case noise | en | Random case flipping |
| Fullwidth/halfwidth | zh | CJK character width conversion |
| Similar char substitution | zh | Visually similar CJK glyphs |
| Homoglyph substitution | ru | Cyrillic ↔ Latin look-alikes |

All generated samples are labeled `0` (machine/AI-origin).

### Model

**Architecture**: `hfl/chinese-roberta-wwm-ext` + classification head (`AutoModelForSequenceClassification`, num_labels=2)

**Input format**: `[CLS] prompt [SEP] text [SEP]`

**Hyperparameters**:

| Parameter | Value |
|-----------|-------|
| max_length | 256 |
| batch_size | 16 |
| learning_rate | 2e-5 |
| optimizer | AdamW |
| warmup_ratio | 0.06 |
| epochs | 3 |
| fp16 | True |
| seed | 42 |

### Training Data Distribution

| Split | Total | Human | Machine | zh | en | ru |
|-------|-------|-------|---------|-----|-----|-----|
| train | 10,421 | 5,950 | 4,471 | 3,901 | 5,186 | 1,334 |
| dev | 1,840 | 893 | 947 | 689 | 915 | 236 |

- Evasion samples in train: 2,901 (23.7%)
- Machine text by language: zh=1,189 / en=4,400 / ru=722

### Evaluation

```bash
# Generate predictions
python prediction.py \
    --your-team-name <team> \
    --data-path <test_path> \
    --model-type <model> \
    --result-path <output_dir>/

# Evaluate against ground truth
python evaluate.py \
    --submit-path <output_dir>/<team> \
    --gt-name <ground_truth_path_without_extension>
```

**Metrics**: AUC (primary), ACC, F1

**Scoring**: `(0.6 * AUC + 0.3 * ACC + 0.1 * F1) / 100`

### Submission Format

Excel file (`<team-name>.xlsx`) with two sheets:

| Sheet | Columns |
|-------|---------|
| **predictions** | `prompt`, `text_prediction` (higher = more human) |
| **time** | `Data Volume`, `Time` (total seconds) |

### Data Constraints

- **M4 and HC3 datasets are FORBIDDEN for training** — they constitute the official val/test splits
- AI-origin text → `0` (machine), Human-origin text → `1` (human)
- AI-rewritten machine text still gets label `0`

### Known Limitations

- Language detection uses Unicode-range heuristic — Bulgarian (Cyrillic) may be classified as Russian
- zh/ru machine text source samples are scarce (9 and 2 respectively in LLM-Multitudes); evasion diversity is limited by few source texts
- Back-translation requires stable HuggingFace connection (Helsinki-NLP OPUS models)

---

<a id="简体中文"></a>

## 简体中文

面向 **UCAS_AISAD_TEXT** 竞赛的 AI 生成文本二分类检测项目。

**任务**：给定 `(prompt, text)` 对，判断文本是人类撰写（`1`）还是机器生成（`0`）。

### 环境配置

```bash
# Python 3.10+，推荐使用 conda
conda create -n gtd_env python=3.10
conda activate gtd_env
pip install transformers pandas numpy scikit-learn openpyxl datasets
pip install sentencepiece sacremoses  # 可选，用于回译增强
```

Windows 下务必设置 `PYTHONIOENCODING=utf-8` 避免 GBK 编码错误：
```bash
set PYTHONIOENCODING=utf-8          # cmd
$env:PYTHONIOENCODING="utf-8"       # PowerShell
```

### 仓库结构

```
├── config.py                  # 共享配置（路径、模型、训练超参）
├── prepare_data.py            # 阶段二：构建训练/开发集
├── download_human_text.py     # 下载 Wikipedia 人类文本
├── build_evasion_samples.py   # 阶段三：生成对抗逃避样本
├── prediction.py              # 模型推理 → <team-name>.xlsx
├── evaluate.py                # 计算 AUC/ACC/F1
├── utils/
│   └── model_utils.py         # adjust_prediction_score()
├── train.csv                  # 训练集（10,421 条）
├── dev.csv                    # 内部开发集（1,840 条）
├── datasets/                  # LLM-Multitudes parquet 文件
├── UCAS_AISAD_TEXT-val.csv    # 官方验证集
├── UCAS_AISAD_TEXT-val_label.csv  # 验证集标签
├── UCAS_AISAD_TEXT-test1.csv  # 测试集 1
└── UCAS_AISAD_TEXT-test2.csv  # 测试集 2（逃避攻击样本）
```

### 数据流水线

#### 阶段一：下载人类文本

```bash
python download_human_text.py
```

通过 HuggingFace 流式读取 Wikipedia 文章（zh/en/ru），输出 `human_text.csv`（约 7,000 条，标签=1）。

#### 阶段二：构建训练数据

```bash
python prepare_data.py --human-text-path human_text.csv --max-total 30000
```

- 从 `datasets/` 加载 LLM-Multitudes 机器文本（parquet 格式）
- 统一字段为 `(prompt, text, label)`，对缺失 prompt 的数据构造通用 prompt
- 基于 Unicode 字符范围快速检测语言（无需 ML 依赖，毫秒级）
- 按语言和标签均衡采样（目标比例见 `config.py` 中的 `SAMPLING_TARGETS`）
- 分层划分训练集/开发集

#### 阶段三：生成逃避攻击样本

```bash
# 仅字符/词级扰动（快速，无需联网）：
python build_evasion_samples.py --no-translate

# 包含回译增强（需要 HuggingFace 网络连接）：
python build_evasion_samples.py --max-en-source 300
```

扰动策略：

| 策略 | 适用语言 | 说明 |
|----------|-----------|-------------|
| 打字错误注入 | 全部 | 替换为键盘相邻字符 |
| 字符增删换 | 全部 | 随机字符级噪声 |
| 标点噪声 | 全部 | 增删改标点符号 |
| 空格噪声 | 全部 | 插入/删除空白字符 |
| 词序调换/删除 | 全部 | 相邻词换位、随机遗漏 |
| 大小写噪声 | en | 随机翻转大小写 |
| 全半角转换 | zh | CJK 字符宽度变换 |
| 形近字替换 | zh | 视觉相似的汉字替换 |
| 同形字母替换 | ru | 西里尔字母 ↔ 拉丁字母 |

所有生成样本均标记为 `0`（机器/AI 来源）。

### 模型

**架构**：`hfl/chinese-roberta-wwm-ext` + 分类头（`AutoModelForSequenceClassification`, num_labels=2）

**输入格式**：`[CLS] prompt [SEP] text [SEP]`

**超参数**：

| 参数 | 值 |
|-----------|-------|
| max_length | 256 |
| batch_size | 16 |
| learning_rate | 2e-5 |
| optimizer | AdamW |
| warmup_ratio | 0.06 |
| epochs | 3 |
| fp16 | True |
| seed | 42 |

### 训练数据分布

| 数据集 | 总计 | 人类 | 机器 | zh | en | ru |
|-------|-------|-------|---------|-----|-----|-----|
| train | 10,421 | 5,950 | 4,471 | 3,901 | 5,186 | 1,334 |
| dev | 1,840 | 893 | 947 | 689 | 915 | 236 |

- 训练集中逃避样本：2,901 条（23.7%）
- 各语言机器文本数：zh=1,189 / en=4,400 / ru=722

### 评估

```bash
# 生成预测结果
python prediction.py \
    --your-team-name <队伍名> \
    --data-path <测试集路径> \
    --model-type <模型类型> \
    --result-path <输出目录>/

# 对照真实标签评估
python evaluate.py \
    --submit-path <输出目录>/<队伍名> \
    --gt-name <真实标签路径，不含扩展名>
```

**指标**：AUC（主要）、ACC、F1

**评分公式**：`(0.6 * AUC + 0.3 * ACC + 0.1 * F1) / 100`

### 提交格式

Excel 文件（`<队伍名>.xlsx`），包含两个 sheet：

| Sheet | 列名 |
|-------|---------|
| **predictions** | `prompt`, `text_prediction`（值越大越可能是人类文本） |
| **time** | `Data Volume`, `Time`（总耗时，秒） |

### 数据约束

- **禁止使用 M4 和 HC3 数据集训练** — 它们构成官方验证/测试集
- AI 来源文本 → `0`（机器），人类来源文本 → `1`（人类）
- AI 改写后的机器文本仍标记为 `0`

### 已知局限

- 语言检测使用 Unicode 范围启发式方法 — 保加利亚语（西里尔字母）可能被归类为俄语
- LLM-Multitudes 中 zh/ru 机器文本源样本极少（分别为 9 条和 2 条）；逃避样本多样性受限于少量源文本
- 回译增强需要稳定的 HuggingFace 网络连接（Helsinki-NLP OPUS 模型）
