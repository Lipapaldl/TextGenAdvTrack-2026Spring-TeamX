"""
Download human-written text from Wikipedia for multiple languages.
Output: human_text.csv (prompt, text, label=1, language)
"""
import pandas as pd
import numpy as np
import os
import argparse
from config import DATA_DIR, SEED, SAMPLING_TARGETS

np.random.seed(SEED)

OUT_PATH = os.path.join(DATA_DIR, "human_text.csv")
GENERIC_PROMPTS = {
    "zh": "请围绕给定主题写一段回答。",
    "en": "Please write a passage about the following topic.",
    "ru": "Пожалуйста, напишите текст на следующую тему.",
}

# SAMPLING_TARGETS keys (ISO codes) → Wikipedia dataset configs
WIKI_LANG_CONFIGS = {
    "zh": "20231101.zh",
    "en": "20231101.en",
    "ru": "20231101.ru",
}

LANG_NAMES_TO_ISO = {
    "chinese": "zh",
    "english": "en",
    "russian": "ru",
}


def download_wiki(lang, target_count):
    """Download Wikipedia articles for a given language, returning DataFrame."""
    from datasets import load_dataset

    config = WIKI_LANG_CONFIGS.get(lang)
    if config is None:
        print(f"  {lang}: no Wikipedia config, skipping")
        return pd.DataFrame()

    print(f"  {lang}: streaming Wikipedia ({config})...")
    dataset = load_dataset("wikimedia/wikipedia", config, split="train", streaming=True)

    records = []
    for i, article in enumerate(dataset):
        text = str(article.get("text", "")).strip()
        title = str(article.get("title", "")).strip()
        if len(text) < 100:
            continue

        # Use article title as prompt hint
        records.append({
            "prompt": GENERIC_PROMPTS.get(lang, GENERIC_PROMPTS["en"]),
            "text": text[:2000],  # keep first 2000 chars for reasonable length
            "label": 1,
            "language": lang,
            "source": f"wikipedia/{lang}/{title[:50]}",
        })

        if len(records) >= target_count:
            break

        if i % 5000 == 0:
            print(f"    {lang}: processed {i} articles, kept {len(records)}...")

    print(f"  {lang}: collected {len(records)} samples")
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-lang", type=int, default=None,
                        help="Override per-language count")
    args = parser.parse_args()

    print("=== Downloading Human Text from Wikipedia ===\n")

    frames = []
    for lang, targets in SAMPLING_TARGETS.items():
        if lang == "others":
            continue
        need = args.samples_per_lang or targets["human"]
        if need == 0:
            continue
        df = download_wiki(lang, need)
        if len(df) > 0:
            frames.append(df)

    if not frames:
        print("No data downloaded!")
        return

    result = pd.concat(frames, ignore_index=True)
    result = result.sample(frac=1, random_state=SEED).reset_index(drop=True)

    result.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(result)} human-text samples to {OUT_PATH}")
    print("Language distribution:")
    for lang, cnt in result["language"].value_counts().items():
        print(f"  {lang}: {cnt}")


if __name__ == "__main__":
    main()
