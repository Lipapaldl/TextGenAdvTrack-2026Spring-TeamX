"""
Stage 3: Build evasion attack samples for training.

Augments machine-text data via:
1. Back-translation (en→zh, en→ru) to fill zh/ru machine-text gap
2. Character-level perturbations (typos, punctuation, case, spaces)
3. Word-level perturbations (order swap, deletion)

All generated samples have label=0 (machine/AI-origin).
"""
import pandas as pd
import numpy as np
import os
import argparse
import random
import re
from config import DATA_DIR, SEED

np.random.seed(SEED)
random.seed(SEED)

TRAIN_PATH = os.path.join(DATA_DIR, "train_data", "train.csv")
EVASION_OUT_PATH = os.path.join(DATA_DIR, "train_data", "evasion_samples.csv")

# ── Targets for evasion samples ────────────────────────────────────
# We want ~2500 total evasion samples, focusing on zh/ru
EVASION_TARGETS = {
    "zh": 1000,  # zh machine text: back-translation from en + char noise
    "ru": 500,   # ru machine text: back-translation from en + char noise
    "en": 1000,  # en perturbation diversity
}

# ═════════════════════════════════════════════════════════════════════
# Character-level perturbations
# ═════════════════════════════════════════════════════════════════════

# Keyboard-adjacent character maps for typo simulation
QWERTY_NEIGHBORS = {
    'a': 'qsxz', 'b': 'vghn', 'c': 'xdfv', 'd': 'serfcx', 'e': 'wsdfr',
    'f': 'drtgc', 'g': 'ftyhb', 'h': 'gyujn', 'i': 'ujko', 'j': 'hyuikmn',
    'k': 'jiolm', 'l': 'kop', 'm': 'njk', 'n': 'bhjm', 'o': 'iklp',
    'p': 'ol', 'q': 'was', 'r': 'edft', 's': 'awedxzc', 't': 'rfgy',
    'u': 'yhji', 'v': 'cfgb', 'w': 'qase', 'x': 'zcsd', 'y': 'tghu',
    'z': 'asx',
}

COMMON_PUNCT = [',', '.', '!', '?', ';', ':', '-', '—', '(', ')', '"', "'"]


def _char_swap(text, prob=0.02):
    """Randomly swap adjacent characters."""
    chars = list(text)
    n = len(chars)
    for i in range(n - 1):
        if random.random() < prob and chars[i].isalpha() and chars[i + 1].isalpha():
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return ''.join(chars)


def _char_delete(text, prob=0.01):
    """Randomly delete characters."""
    chars = []
    for c in text:
        if c == ' ' or c == '\n':
            chars.append(c)
        elif random.random() > prob:
            chars.append(c)
    return ''.join(chars)


def _char_insert(text, prob=0.01):
    """Randomly insert duplicate of previous character (simulates key bounce)."""
    chars = []
    for i, c in enumerate(text):
        if i > 0 and c.isalpha() and random.random() < prob:
            chars.append(chars[-1])
        chars.append(c)
    return ''.join(chars)


def _char_typo(text, prob=0.015):
    """Replace character with keyboard neighbor."""
    chars = list(text)
    for i, c in enumerate(chars):
        low = c.lower()
        if low in QWERTY_NEIGHBORS and random.random() < prob:
            replacement = random.choice(QWERTY_NEIGHBORS[low])
            if c.isupper():
                replacement = replacement.upper()
            chars[i] = replacement
    return ''.join(chars)


def _punctuation_noise(text, prob=0.03):
    """Randomly add/remove/change punctuation."""
    chars = list(text)
    # Remove some punctuation
    for i in range(len(chars) - 1, -1, -1):
        if chars[i] in ',.!?;:' and random.random() < prob:
            del chars[i]
    # Add random punctuation
    if len(chars) > 10:
        insertions = max(1, int(len(chars) * prob * 0.5))
        for _ in range(insertions):
            pos = random.randint(1, len(chars) - 2)
            if chars[pos - 1].isalpha() and chars[pos] == ' ':
                punct = random.choice(COMMON_PUNCT[:6])
                chars.insert(pos, punct)
    return ''.join(chars)


def _case_noise(text, prob=0.02):
    """Randomly change case of letters (English/Cyrillic only effective)."""
    chars = list(text)
    for i, c in enumerate(chars):
        if c.isalpha() and random.random() < prob:
            if c.islower():
                chars[i] = c.upper()
            else:
                chars[i] = c.lower()
    return ''.join(chars)


def _space_noise(text, prob=0.015):
    """Insert/remove spaces randomly."""
    chars = list(text)
    # Remove spaces
    for i in range(len(chars) - 1, 0, -1):
        if chars[i] == ' ' and random.random() < prob * 0.5:
            del chars[i]
    # Insert extra spaces
    for i in range(len(chars) - 1, 0, -1):
        if chars[i].isalpha() and chars[i - 1] != ' ' and random.random() < prob * 0.5:
            chars.insert(i, ' ')
    return ''.join(chars)


def _word_swap(text, prob=0.03):
    """Randomly swap adjacent words."""
    words = text.split()
    for i in range(len(words) - 1):
        if random.random() < prob and len(words[i]) > 2 and len(words[i + 1]) > 2:
            words[i], words[i + 1] = words[i + 1], words[i]
    return ' '.join(words)


def _word_delete(text, prob=0.02):
    """Randomly delete words (simulates omission)."""
    words = text.split()
    if len(words) < 5:
        return text
    result = []
    for w in words:
        if len(w) <= 1 or random.random() > prob:
            result.append(w)
    if len(result) == 0:
        return text
    return ' '.join(result)


def apply_light_perturbations(text, intensity=1):
    """
    Apply 1-3 random character/word perturbations.
    intensity: 1=light, 2=medium, 3=heavy
    """
    strategies = [
        ('char_swap', _char_swap),
        ('char_delete', _char_delete),
        ('char_insert', _char_insert),
        ('char_typo', _char_typo),
        ('punct_noise', _punctuation_noise),
        ('space_noise', _space_noise),
        ('word_swap', _word_swap),
        ('word_delete', _word_delete),
    ]

    n_perturb = random.randint(1, min(intensity + 1, 4))
    chosen = random.sample(strategies, min(n_perturb, len(strategies)))

    result = text
    for name, fn in chosen:
        prob = random.uniform(0.008, 0.025)  # vary intensity per strategy
        try:
            result = fn(result, prob=prob)
        except Exception:
            pass

    if not isinstance(result, str) or len(result.strip()) < 20:
        return text  # fallback to original
    return result


def apply_case_noise_en(text):
    """English-specific case perturbation."""
    return _case_noise(text, prob=random.uniform(0.015, 0.04))


# ═════════════════════════════════════════════════════════════════════
# Back-translation (en→zh, en→ru) via HuggingFace MarianMT
# ═════════════════════════════════════════════════════════════════════

def load_translation_models():
    """Load Helsinki-NLP OPUS translation models (lazy, cached)."""
    from transformers import MarianMTModel, MarianTokenizer

    models = {}

    model_pairs = [
        ('en→zh', 'Helsinki-NLP/opus-mt-en-zh'),
        ('en→ru', 'Helsinki-NLP/opus-mt-en-ru'),
        ('zh→en', 'Helsinki-NLP/opus-mt-zh-en'),
        ('ru→en', 'Helsinki-NLP/opus-mt-ru-en'),
    ]

    for name, model_id in model_pairs:
        try:
            print(f"  Loading {name} ({model_id})...", flush=True)
            tokenizer = MarianTokenizer.from_pretrained(model_id)
            model = MarianMTModel.from_pretrained(model_id)
            models[name] = (model, tokenizer)
        except Exception as e:
            print(f"  WARNING: Could not load {name}: {e}")

    return models


def batch_translate(model, tokenizer, texts, max_length=512):
    """Batch translate texts using MarianMT model."""
    results = []
    batch_size = 16

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        # Truncate input
        batch = [t[:2000] for t in batch]

        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=max_length)

        outputs = model.generate(**inputs, max_length=max_length,
                                 num_beams=1, do_sample=False)

        translated = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results.extend(translated)

        if (i + batch_size) % 200 == 0:
            print(f"    Translated {min(i + batch_size, len(texts))}/{len(texts)}...", flush=True)

    return results


def back_translate(source_texts, src_lang, tgt_lang, models):
    """
    src → tgt translation (one-way generation of target-language machine text).
    Returns texts in tgt_lang.
    """
    pair_key = f'{src_lang}→{tgt_lang}'
    if pair_key not in models:
        print(f"  WARNING: model {pair_key} not available, skipping")
        return []

    model, tokenizer = models[pair_key]
    translated = batch_translate(model, tokenizer, source_texts)
    return translated


# ═════════════════════════════════════════════════════════════════════
# Main pipeline
# ═════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Build evasion attack samples")
    parser.add_argument("--no-translate", action="store_true",
                        help="Skip back-translation (use char noise only)")
    parser.add_argument("--translate-only", action="store_true",
                        help="Only do back-translation, skip char noise")
    parser.add_argument("--max-en-source", type=int, default=2000,
                        help="Max English machine texts to use as translation source")
    args = parser.parse_args()

    print("=== Stage 3: Building Evasion Attack Samples ===\n")

    # ── Load train data ──
    print("[1/4] Loading training data...")
    df = pd.read_csv(TRAIN_PATH)
    machine_df = df[df["label"] == 0].copy()
    en_machine = machine_df[machine_df["language"] == "en"]
    print(f"  Machine-text samples available: {len(machine_df)}")
    print(f"  en machine-text: {len(en_machine)}")

    evasion_frames = []

    # ── Back-translation: en→zh, en→ru ──
    if not args.no_translate:
        print("\n[2/4] Back-translation (en→zh, en→ru)...")

        models = load_translation_models()

        if models:
            # Sample source texts
            n_per_target = min(args.max_en_source, len(en_machine))
            source_texts = en_machine.sample(n=n_per_target, random_state=SEED)["text"].tolist()

            # en → zh
            zh_count = min(EVASION_TARGETS["zh"] // 2, len(source_texts))
            zh_source = source_texts[:zh_count]
            zh_translated = back_translate(zh_source, "en", "zh", models)
            if zh_translated:
                zh_df = pd.DataFrame({
                    "prompt": GENERIC_PROMPTS["zh"],
                    "text": zh_translated,
                    "label": 0,
                    "language": "zh",
                    "source": "evasion/back_translate_en2zh",
                })
                evasion_frames.append(zh_df)
                print(f"  Generated {len(zh_df)} zh machine-text via en→zh translation")

            # en → ru
            ru_count = min(EVASION_TARGETS["ru"] // 2, len(source_texts))
            ru_source = source_texts[zh_count:zh_count + ru_count]
            ru_translated = back_translate(ru_source, "en", "ru", models)
            if ru_translated:
                ru_df = pd.DataFrame({
                    "prompt": GENERIC_PROMPTS["ru"],
                    "text": ru_translated,
                    "label": 0,
                    "language": "ru",
                    "source": "evasion/back_translate_en2ru",
                })
                evasion_frames.append(ru_df)
                print(f"  Generated {len(ru_df)} ru machine-text via en→ru translation")
        else:
            print("  No translation models loaded, skipping back-translation")

    # ── Character/word-level perturbations ──
    if not args.translate_only:
        print("\n[3/4] Character/word-level perturbations...")

        for lang, target_n in EVASION_TARGETS.items():
            lang_machine = machine_df[machine_df["language"] == lang]
            if len(lang_machine) == 0:
                print(f"  {lang}: no machine-text source, skipping")
                continue

            # Each source sample can be perturbed multiple times with different intensities
            n_source = min(len(lang_machine), target_n)
            source = lang_machine.sample(n=n_source, random_state=SEED)
            n_variants = max(1, target_n // n_source)

            texts = []
            for _, row in source.iterrows():
                for intensity in range(1, n_variants + 1):
                    perturbed = apply_light_perturbations(row["text"], intensity=intensity)
                    if perturbed != row["text"]:
                        texts.append(perturbed)

            # Add case noise for en
            if lang == "en":
                extra_n = min(target_n // 4, n_source)
                extra_source = lang_machine.sample(n=extra_n, random_state=SEED + 1)
                for _, row in extra_source.iterrows():
                    perturbed = apply_case_noise_en(row["text"])
                    if perturbed != row["text"]:
                        texts.append(perturbed)

            if texts:
                texts = texts[:target_n]
                lang_df = pd.DataFrame({
                    "prompt": source["prompt"].iloc[0] if len(source) > 0 else "",
                    "text": texts,
                    "label": 0,
                    "language": lang,
                    "source": f"evasion/char_noise_{lang}",
                })
                evasion_frames.append(lang_df)
                print(f"  {lang}: generated {len(lang_df)} perturbed samples")

    # ── Merge and save ──
    print("\n[4/4] Merging and saving...")

    if not evasion_frames:
        print("  ERROR: No evasion samples generated!")
        return

    evasion_df = pd.concat(evasion_frames, ignore_index=True)
    # Shuffle
    evasion_df = evasion_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Deduplicate on text hash
    evasion_df = evasion_df.drop_duplicates(subset=["text"])

    # Truncate texts to reasonable length
    evasion_df["text"] = evasion_df["text"].astype(str).str[:3000]

    evasion_df.to_csv(EVASION_OUT_PATH, index=False)
    print(f"\nSaved {len(evasion_df)} evasion samples to {EVASION_OUT_PATH}")
    print("Language distribution:")
    for lang, cnt in evasion_df["language"].value_counts().items():
        print(f"  {lang}: {cnt}")
    print(f"Label distribution:")
    for lbl, cnt in evasion_df["label"].value_counts().items():
        print(f"  label={lbl}: {cnt}")

    # ── Merge suggestion ──
    print(f"\nTo merge with training data:")
    print(f"  python -c \"import pandas as pd; train=pd.read_csv('train.csv'); " +
          "evasion=pd.read_csv('evasion_samples.csv'); " +
          "merged=pd.concat([train, evasion], ignore_index=True); " +
          "merged.to_csv('train_with_evasion.csv', index=False); " +
          "print(f'Merged train: {len(merged)} rows')\"")


GENERIC_PROMPTS = {
    "zh": "请围绕给定主题写一段回答。",
    "en": "Please write a passage about the following topic.",
    "ru": "Пожалуйста, напишите текст на следующую тему.",
}

if __name__ == "__main__":
    main()
