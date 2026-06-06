# UCAS AISAD TEXT — AI-Generated Text Detection / AI生成文本检测

[English](#english) | [简体中文](#简体中文)

---

<a id="english"></a>

## English

Binary classification for detecting AI-generated text, developed for the **UCAS_AISAD_TEXT** competition.

**Task**: Given a `(prompt, text)` pair, predict whether the text is human-written (`1`) or machine-generated (`0`).

### Setup
install pytorch 2.7
```bash
# Python 3.10+ with conda
conda create -n gtd_env python=3.10
conda activate gtd_env
pip install -r requirements.txt
```

On Windows, always set `PYTHONIOENCODING=utf-8` to avoid GBK encoding errors:
```bash
set PYTHONIOENCODING=utf-8          # cmd
$env:PYTHONIOENCODING="utf-8"       # PowerShell

```

### Repository Structure

```
├── README.md
├── requirements.txt           # Key Python dependencies
├── instruction.pdf            # Project instruction document
├── config.py                  # Shared config: paths, model, hyperparameters
├── download_human_text.py     # Stage 1: download external human text
├── prepare_data.py            # Stage 2: build train/dev data
├── build_evasion_samples.py   # Stage 3: generate evasion samples
├── train.py                   # Stage 4: fine-tune Chinese RoBERTa-wwm
├── prediction.py              # Generate submission Excel
├── evaluate.py                # Compute AUC/ACC/F1 against ground truth
├── data/
│   ├── human_text.csv         # External human-written text
│   ├── train_data/
│   │   ├── train.csv          # Training set
│   │   ├── dev.csv            # Internal dev set
│   │   ├── evasion_samples.csv
│   │   └── evasion_samples_extra.csv
│   └── Official_data/
│       ├── UCAS_AISAD_TEXT-val.csv
│       ├── UCAS_AISAD_TEXT-val_label.csv
│       └── UCAS_AISAD_TEXT-test1.csv
├── checkpoints/               # Saved model checkpoints
│   ├── exp1_no_evasion/
│   │   ├── best/              # Best checkpoint for Exp-1
│   │   ├── last/              # Last epoch checkpoint for Exp-1
│   │   └── history.json       # Exp-1 training/evaluation history
│   ├── exp2_evasion/
│   │   ├── best/              # Best checkpoint for Exp-2
│   │   ├── last/              # Last epoch checkpoint for Exp-2
│   │   └── history.json       # Exp-2 training/evaluation history
│   ├── exp3_evasion_10/
│   │   └── best/              # Best checkpoint for 10% evasion experiment
│   └── roberta_wwm/
│       └── history.json       # Earlier default-run history
├── results/
│   └── your-team-name.xlsx    # Generated submission workbook
├── output/                    # MinerU/PDF conversion artifacts
└── utils/
    ├── helper.py
    └── model_utils.py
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

#### Stage 4: Fine-tune the Detector

```bash
# Exp-1: original training data only
python train.py --no-evasion --output-dir checkpoints/exp1_no_evasion

# Exp-2: original training data + all evasion samples
python train.py --output-dir checkpoints/exp2_full_evasion

# Exp-3: original training data + different evasion ratios
python train.py --evasion-frac 0.1 --output-dir checkpoints/exp3_evasion_10
python train.py --evasion-frac 0.2 --output-dir checkpoints/exp3_evasion_20
python train.py --evasion-frac 0.3 --output-dir checkpoints/exp3_evasion_30
```

`train.py` loads `train.csv`, optionally samples and merges evasion data, keeps `dev.csv` for internal monitoring, evaluates on the official validation set, and saves the best checkpoint by official validation AUC. The input is encoded as a sentence pair: `tokenizer(prompt, text)`, equivalent to `[CLS] prompt [SEP] text [SEP]`. The submitted score is the class-1 probability, i.e. `P(human_text | prompt, text)`.

Each saved `best/` or `last/` checkpoint includes a `training_summary.json` file. Its top-level fields are:

- `epoch`: the epoch number when this checkpoint was saved.
- `metrics`: training loss plus `dev` and `official_val` metrics. Each validation block contains `count`, `accuracy`, `f1`, `auc`, `loss`, and `by_language` for per-language results.
- `args`: command-line arguments used for the run, including data paths, output directory, batch size, max length, and evasion settings.
- `label_mapping`: label definition, where `machine_text=0` and `human_text=1`.
- `text_prediction`: the submitted probability definition, `softmax(logits)[:, 1]`.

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
- The current training data can contain source-style shortcuts: many human samples come from Wikipedia/external human text, while machine samples come from LLM-Multitudes or evasion generation. This can make the internal dev set look overly strong while official validation remains close to random.
- The internal dev set is useful for training diagnostics only. Official validation metrics should be treated as the primary model-selection signal because they better reflect the target distribution.
- Better generalization likely requires more same-prompt human/machine pairs, more natural human sources such as QA/forum/comment-style text, balanced language-label coverage, and source-aware train/dev splitting.

---

<a id="简体中文"></a>

## 简体中文

面向 **UCAS_AISAD_TEXT** 竞赛的 AI 生成文本二分类检测项目。

**任务**：给定 `(prompt, text)` 对，判断文本是人类撰写（`1`）还是机器生成（`0`）。

### 环境配置
install pytorch 2.x
```bash
# Python 3.10+ with conda
conda create -n gtd_env python=3.10
conda activate gtd_env
pip install -r requirements.txt
```

Windows 下务必设置 `PYTHONIOENCODING=utf-8` 避免 GBK 编码错误：
```bash
set PYTHONIOENCODING=utf-8          # cmd
$env:PYTHONIOENCODING="utf-8"       # PowerShell
```

### 仓库结构

```
├── README.md
├── requirements.txt           # 关键 Python 依赖
├── instruction.pdf            # 项目说明文档
├── config.py                  # 共享配置：路径、模型、训练超参
├── download_human_text.py     # 阶段一：下载外部人类文本
├── prepare_data.py            # 阶段二：构建训练/开发集
├── build_evasion_samples.py   # 阶段三：生成逃避攻击样本
├── train.py                   # 阶段四：微调 Chinese RoBERTa-wwm
├── prediction.py              # 生成提交 Excel
├── evaluate.py                # 计算 AUC/ACC/F1
├── data/
│   ├── human_text.csv         # 外部人类文本
│   ├── train_data/
│   │   ├── train.csv          # 训练集
│   │   ├── dev.csv            # 内部开发集
│   │   ├── evasion_samples.csv # 逃逸样本 
│   │   └── evasion_samples_extra.csv # 逃逸样本 
│   └── Official_data/
│       ├── UCAS_AISAD_TEXT-val.csv # 官方验证集
│       ├── UCAS_AISAD_TEXT-val_label.csv # 官方验证集标签
│       └── UCAS_AISAD_TEXT-test1.csv # 测试集（要提交的）
├── checkpoints/               # 保存的模型 checkpoint
│   ├── exp1_no_evasion/
│   │   ├── best/              # Exp-1 最佳 checkpoint
│   │   ├── last/              # Exp-1 最后一轮 checkpoint
│   │   └── history.json       # Exp-1 训练和评估历史
│   ├── exp2_evasion/
│   │   ├── best/              # Exp-2 最佳 checkpoint
│   │   ├── last/              # Exp-2 最后一轮 checkpoint
│   │   └── history.json       # Exp-2 训练和评估历史
│   ├── exp3_evasion_10/
│   │   └── best/              # 10% 逃避样本实验的最佳 checkpoint
│   └── roberta_wwm/
│       └── history.json       # 早期默认运行的历史记录
├── results/
│   └── your-team-name.xlsx    # 已生成的提交文件
└── utils/
    ├── helper.py
    └── model_utils.py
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

#### 阶段四：微调检测模型

```bash
# Exp-1：仅使用原始训练数据
python train.py --no-evasion --output-dir checkpoints/exp1_no_evasion

# Exp-2：原始训练数据 + 全量逃避样本
python train.py --output-dir checkpoints/exp2_full_evasion

# Exp-3：原始训练数据 + 不同比例逃避样本
python train.py --evasion-frac 0.1 --output-dir checkpoints/exp3_evasion_10
python train.py --evasion-frac 0.2 --output-dir checkpoints/exp3_evasion_20
python train.py --evasion-frac 0.3 --output-dir checkpoints/exp3_evasion_30
```
训练时如果遇到huggingface网络问题加载不了模型：
linux系统：

训练前执行：

export HF_ENDPOINT=https://hf-mirror.com

windows系统：

$env:HF_ENDPOINT = "https://hf-mirror.com"

`train.py` 会读取 `train.csv`，按需采样并合并逃避样本，保留 `dev.csv` 作为内部训练监控，在官方验证集上计算整体与分语言指标，并按官方验证集 AUC 保存最佳 checkpoint。模型输入使用句对编码：`tokenizer(prompt, text)`，等价于 `[CLS] prompt [SEP] text [SEP]`。最终提交的 `text_prediction` 是类别 1 的概率，即 `P(human_text | prompt, text)`。

每个保存的 `best/` 或 `last/` checkpoint 中都会包含 `training_summary.json`。其顶层字段含义如下：

- `epoch`：保存该 checkpoint 时的轮数。
- `metrics`：训练损失以及 `dev`、`official_val` 的评估指标。每个验证块包含 `count`、`accuracy`、`f1`、`auc`、`loss` 和按语言统计的 `by_language`。
- `args`：本次运行使用的命令行参数，包括数据路径、输出目录、batch size、max length、逃避样本设置等。
- `label_mapping`：标签定义，`machine_text=0`，`human_text=1`。
- `text_prediction`：提交概率的定义，即 `softmax(logits)[:, 1]`。

### 模型

**架构**：`hfl/chinese-roberta-wwm-ext` + 分类头（`AutoModelForSequenceClassification`, num_labels=2）

**输入格式**：`[CLS] prompt [SEP] text [SEP]`

**超参数**：

| 参数 | 值     |
|-----------|-------|
| max_length | 256   |
| batch_size | 16    |
| learning_rate | 2e-5  |
| optimizer | AdamW |
| warmup_ratio | 0.06  |
| epochs | 5     |
| fp16 | True  |
| seed | 42    |

### 训练数据分布

| 数据集 | 总计 | 人类 | 机器 | zh | en | ru |
|-------|-------|-------|---------|-----|-----|-----|
| train | 10,421 | 5,950 | 4,471 | 3,901 | 5,186 | 1,334 |
| dev | 1,840 | 893 | 947 | 689 | 915 | 236 |

- 训练集中逃避样本：2,901 条（23.7%）
- 训练集中各语言机器文本数：zh=1,189 / en=4,400 / ru=722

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
results/your-team-name.xlsx 采用逃逸样本比例50的模型预测checkpoints/exp3_evasion_50（目前AUC最好的）
包含两个 sheet：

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
- 当前训练数据可能存在来源风格捷径：许多人类样本来自 Wikipedia，而机器样本来自 LLM-Multitudes 或逃避样本生成。这会导致内部 dev 表现虚高，但官方验证集接近随机。
- 内部 dev 更适合做训练过程监控，不应作为最终模型选择的主要依据；官方验证集指标更接近目标分布，应优先参考。
- 若要提升泛化能力，需要补充同 prompt 的 human/machine 配对、更多问答/论坛/评论类**自然人类文本**、按语言和标签平衡的数据，以及按来源划分的 train/dev。
