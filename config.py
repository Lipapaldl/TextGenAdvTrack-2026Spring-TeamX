"""
Shared configuration for UCAS_AISAD_TEXT — AI-generated text detection.
"""
import os

# ── Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TRAIN_DATA_DIR = os.path.join(DATA_DIR, "train_data")
OFFICIAL_DATA_DIR = os.path.join(DATA_DIR, "Official_data")

TRAIN_PATH = os.path.join(TRAIN_DATA_DIR, "train.csv")
DEV_PATH = os.path.join(TRAIN_DATA_DIR, "dev.csv")
EVASION_PATHS = [
    os.path.join(TRAIN_DATA_DIR, "evasion_samples.csv"),
    os.path.join(TRAIN_DATA_DIR, "evasion_samples_extra.csv"),
]
HUMAN_TEXT_PATH = os.path.join(DATA_DIR, "human_text.csv")

VAL_PATH = os.path.join(OFFICIAL_DATA_DIR, "UCAS_AISAD_TEXT-val.csv")
VAL_LABEL_PATH = os.path.join(OFFICIAL_DATA_DIR, "UCAS_AISAD_TEXT-val_label.csv")
TEST1_PATH = os.path.join(OFFICIAL_DATA_DIR, "UCAS_AISAD_TEXT-test1.csv")
TEST2_PATH = os.path.join(OFFICIAL_DATA_DIR, "UCAS_AISAD_TEXT-test2.csv")

RESULT_DIR = os.path.join(PROJECT_ROOT, "results")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ── Team ───────────────────────────────────────────────────────────
TEAM_NAME = "your-team-name"

# ── Model ──────────────────────────────────────────────────────────
MODEL_NAME = "hfl/chinese-roberta-wwm-ext"
MODEL_TYPE = "your-model"  # identifier used by adjust_prediction_score
NUM_LABELS = 2
MAX_LENGTH = 512 # reduce to 256 if VRAM limited, otherwise 512

# ── Training ───────────────────────────────────────────────────────
BATCH_SIZE = 16
LEARNING_RATE = 1e-5
EPOCHS = 5
WARMUP_RATIO = 0.06
FP16 = True
SEED = 42

# ── Data sampling targets (per language, per class) ────────────────
# Used to balance training data; "others" catches low-resource languages
SAMPLING_TARGETS = {
    "zh":     {"machine": 500,  "human": 4000},
    "en":     {"machine": 4000, "human": 2000},
    "ru":     {"machine": 200,  "human": 1000},
    "others":  {"machine": 3000, "human": 2000},
}
EVASION_SAMPLE_COUNT = 3000  # additional machine-labeled evasion samples

# ── Submission ─────────────────────────────────────────────────────
SUBMIT_DIR = RESULT_DIR  # output path for <team-name>.xlsx
