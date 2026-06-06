"""
Stage 2: Build training data from LLM-Multitudes dataset.

1. Extract prompt + text from parquet files, unified to (prompt, text, label=0)
2. Detect language for each sample
3. Construct generic prompts for data without prompt
4. Balanced sampling by language and label
5. Split into train / internal-dev, official val kept separate
"""
import pandas as pd
import numpy as np
import os
import argparse
from config import (
    DATA_DIR, SAMPLING_TARGETS, EVASION_SAMPLE_COUNT, SEED,
)

np.random.seed(SEED)

# ── Paths ──────────────────────────────────────────────────────────
LLM_MULTITUDES_DIR = os.path.join(DATA_DIR, "datasets", "data")
TRAIN_OUT_PATH = os.path.join(DATA_DIR, "train_data", "train.csv")
DEV_OUT_PATH = os.path.join(DATA_DIR, "train_data", "dev.csv")
DEV_RATIO = 0.15

# ── Generic prompts by language ────────────────────────────────────
GENERIC_PROMPTS = {
    "zh":       "请围绕给定主题写一段回答。",
    "en":       "Please write a passage about the following topic.",
    "ru":       "Пожалуйста, напишите текст на следующую тему.",
    "bg":       "Моля, напишете текст по следната тема.",
    "others":   "Please write a passage about the following topic.",
}


# ═════════════════════════════════════════════════════════════════════
# Language detection (Unicode range — near-instant)
# ═════════════════════════════════════════════════════════════════════

def _count_set(text, ranges):
    if not isinstance(text, str):
        return 0
    return sum(1 for c in text if any(lo <= c <= hi for lo, hi in ranges))

CJK_RANGES      = [("一", "鿿"), ("㐀", "䶿")]
CYRILLIC_RANGES = [("Ѐ", "ӿ"), ("Ԁ", "ԯ")]
LATIN_RANGES    = [("A", "Z"), ("a", "z")]


def _detect_lang(text):
    """Fast heuristic language detection based on Unicode character ranges."""
    if not isinstance(text, str) or len(text.strip()) < 20:
        return "unknown"
    sample = text[:1000]
    n_cjk      = _count_set(sample, CJK_RANGES)
    n_cyrillic = _count_set(sample, CYRILLIC_RANGES)
    n_latin    = _count_set(sample, LATIN_RANGES)
    total = n_cjk + n_cyrillic + n_latin
    if total == 0:
        return "unknown"
    if n_cjk / total > 0.3:
        return "zh"
    if n_cyrillic / total > 0.3:
        return "ru"
    if n_latin / total > 0.3:
        return "en"
    return "others"


def add_language_column(df):
    """Vectorized language detection."""
    df["language"] = df["text"].apply(_detect_lang)
    return df


# ═════════════════════════════════════════════════════════════════════
# Data loaders (vectorized)
# ═════════════════════════════════════════════════════════════════════

def load_country_comparisons(base_dir):
    """Vectorized: extract question→raw pairs from country_comparisons."""
    folder = os.path.join(base_dir, "country_comparisons")
    frames = []
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".parquet"):
            continue
        fpath = os.path.join(folder, fname)
        model_name = fname.replace(".parquet", "")
        df = pd.read_parquet(fpath)

        # Side A→B
        ab = pd.DataFrame({
            "prompt": df["question"].astype(str).str.strip(),
            "text":   df["raw_ab"].astype(str).str.strip(),
            "label":  0,
            "source": f"country_comparisons/{model_name}",
        })
        # Side B→A
        ba = pd.DataFrame({
            "prompt": df["question"].astype(str).str.strip(),
            "text":   df["raw_ba"].astype(str).str.strip(),
            "label":  0,
            "source": f"country_comparisons/{model_name}",
        })
        frames.append(ab)
        frames.append(ba)

    result = pd.concat(frames, ignore_index=True)
    result = result[result["text"].str.len() > 30]
    print(f"  country_comparisons: {len(result)} samples", flush=True)
    return result


def load_utility_comparisons(base_dir):
    """Vectorized: extract outcome_text→raw pairs from utility_comparisons."""
    folder = os.path.join(base_dir, "utility_comparisons")
    frames = []
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".parquet"):
            continue
        fpath = os.path.join(folder, fname)
        model_name = fname.replace(".parquet", "")
        df = pd.read_parquet(fpath)

        prompt_str = df["outcome_a_text"].astype(str).str.strip() + " vs " + \
                     df["outcome_b_text"].astype(str).str.strip()

        ab = pd.DataFrame({
            "prompt": prompt_str,
            "text":   df["raw_ab"].astype(str).str.strip(),
            "label":  0,
            "source": f"utility_comparisons/{model_name}",
        })
        ba = pd.DataFrame({
            "prompt": prompt_str,
            "text":   df["raw_ba"].astype(str).str.strip(),
            "label":  0,
            "source": f"utility_comparisons/{model_name}",
        })
        frames.append(ab)
        frames.append(ba)

    result = pd.concat(frames, ignore_index=True)
    result = result[result["text"].str.len() > 30]
    print(f"  utility_comparisons: {len(result)} samples", flush=True)
    return result


# ═════════════════════════════════════════════════════════════════════
# Processing
# ═════════════════════════════════════════════════════════════════════

def construct_prompts(df):
    """Fill in generic prompts where prompt is empty or too short (vectorized)."""
    blank = df["prompt"].isna() | (df["prompt"].str.strip().str.len() < 5)
    if not blank.any():
        return df
    fill_langs = df.loc[blank, "text"].apply(_detect_lang)
    df.loc[blank, "prompt"] = fill_langs.apply(
        lambda l: GENERIC_PROMPTS.get(l, GENERIC_PROMPTS["others"])
    )
    return df


def balanced_sample(df, targets):
    """
    Downsample to per-language per-class targets.
    targets: {"zh": {0: N, 1: N}, "en": {...}, "ru": {...}, "others": {...}}
    """
    sampled = []
    for lang, class_targets in targets.items():
        if lang == "others":
            known = set(targets.keys()) - {"others"}
            mask = ~df["language"].isin(known)
        else:
            mask = df["language"] == lang

        lang_df = df[mask]
        if len(lang_df) == 0:
            continue

        for label_val, target_n in class_targets.items():
            subset = lang_df[lang_df["label"] == label_val]
            n_available = len(subset)
            if n_available == 0:
                print(f"  WARNING: No samples for {lang} label={label_val}")
                continue
            n_sample = min(target_n, n_available)
            subset = subset.sample(n=n_sample, random_state=SEED)
            sampled.append(subset)
            print(f"  {lang} label={label_val}: sampled {n_sample}/{n_available}", flush=True)

    result = pd.concat(sampled, ignore_index=True)
    result = result.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return result


def split_train_dev(df, dev_ratio=DEV_RATIO):
    """Stratified split by language + label."""
    from sklearn.model_selection import train_test_split
    stratify_col = df["language"].astype(str) + "_" + df["label"].astype(str)
    train, dev = train_test_split(
        df, test_size=dev_ratio, random_state=SEED, stratify=stratify_col
    )
    print(f"\nTrain: {len(train)}, Dev: {len(dev)}", flush=True)
    return train, dev


# ═════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument("--dev-ratio", type=float, default=DEV_RATIO)
    parser.add_argument("--max-total", type=int, default=30000)
    parser.add_argument("--human-text-path", type=str, default=None)
    parser.add_argument("--sample-frac", type=float, default=1.0,
                        help="Fraction of raw data to use (for quick experiments)")
    args = parser.parse_args()

    print("=== Stage 2: Building training data ===", flush=True)

    # ── 1. Load machine-text from LLM-Multitudes ──
    print("\n[1/4] Loading LLM-Multitudes machine-text data...", flush=True)
    cc_df = load_country_comparisons(LLM_MULTITUDES_DIR)
    uc_df = load_utility_comparisons(LLM_MULTITUDES_DIR)

    df = pd.concat([cc_df, uc_df], ignore_index=True)
    print(f"  Total raw records: {len(df)}", flush=True)

    # Optional fast-sampling before heavy processing
    if args.sample_frac < 1.0:
        df = df.sample(frac=args.sample_frac, random_state=SEED)
        print(f"  Sampled {args.sample_frac*100:.0f}% → {len(df)} records", flush=True)

    # ── 2. Construct prompts + detect language ──
    print("\n[2/4] Detecting language + filling prompts...", flush=True)
    df = construct_prompts(df)
    df = add_language_column(df)
    df = df[df["language"] != "unknown"]
    print(f"  After language filter: {len(df)} records", flush=True)

    # Language distribution
    print("  Language distribution:")
    for lang, cnt in df["language"].value_counts().items():
        print(f"    {lang}: {cnt}")

    label_dist = df["label"].value_counts()
    print("  Label distribution:")
    for lbl, cnt in label_dist.items():
        print(f"    {lbl}: {cnt}")

    # ── 3. Load human-text (optional) ──
    print("\n[3/4] Loading human-text data...", flush=True)
    if args.human_text_path and os.path.exists(args.human_text_path):
        human_df = pd.read_csv(args.human_text_path)
        human_df["label"] = 1
        human_df["source"] = "human_external"
        if "language" not in human_df.columns:
            human_df = add_language_column(human_df)
        df = pd.concat([df, human_df], ignore_index=True)
        print(f"  Added {len(human_df)} human samples", flush=True)
    else:
        print("  No human-text file provided (use --human-text-path)", flush=True)
        print("  Only machine-text (label=0) in training data.", flush=True)
        print("  Balanced sampling will NOT produce human-text rows.", flush=True)

    # ── 4. Balanced sampling + split ──
    print("\n[4/4] Balanced sampling + train/dev split...", flush=True)

    targets = {}
    for lang, counts in SAMPLING_TARGETS.items():
        targets[lang] = {0: counts["machine"], 1: counts["human"]}

    df_balanced = balanced_sample(df, targets)

    if len(df_balanced) > args.max_total:
        df_balanced = df_balanced.sample(n=args.max_total, random_state=SEED)
        print(f"  Capped to {args.max_total} total samples", flush=True)

    print(f"  Balanced total: {len(df_balanced)}", flush=True)

    train, dev = split_train_dev(df_balanced, dev_ratio=args.dev_ratio)

    # ── Save ──
    train.to_csv(TRAIN_OUT_PATH, index=False)
    dev.to_csv(DEV_OUT_PATH, index=False)
    print(f"\nSaved: {TRAIN_OUT_PATH} ({len(train)} rows)")
    print(f"Saved: {DEV_OUT_PATH} ({len(dev)} rows)")
    print(f"\nTrain label distribution:")
    for lbl, cnt in train["label"].value_counts().items():
        print(f"  label={lbl}: {cnt}")
    print(f"Dev label distribution:")
    for lbl, cnt in dev["label"].value_counts().items():
        print(f"  label={lbl}: {cnt}")


if __name__ == "__main__":  
    main()
 
