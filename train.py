"""
阶段 4: fine-tune Chinese RoBERTa-wwm .

数据集
  train.csv + evasion_samples*.csv -> 训练（evasion为逃逸数据）
  dev.csv                           -> 开发集（数据量有点少  其实没啥用 主要用老师给的val作为验证）
  UCAS_AISAD_TEXT-val.csv           -> 验证集

标签:
  0 = machine_text
  1 = human_text

模型输入：
    input:[cls]prompt[sep]text[sep]
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DEV_PATH,
    EPOCHS,
    EVASION_PATHS,
    FP16,
    LEARNING_RATE,
    MAX_LENGTH,
    MODEL_NAME,
    NUM_LABELS,
    SEED,
    TRAIN_PATH,
    VAL_PATH,
    WARMUP_RATIO,
)


REQUIRED_TRAIN_COLUMNS = {"prompt", "text", "label"}

CJK_RANGES = [("一", "鿿"), ("㐀", "䶿")]#zh
CYRILLIC_RANGES = [("Ѐ", "ӿ"), ("Ԁ", "ԯ")]#ru
LATIN_RANGES = [("A", "Z"), ("a", "z")]#en


class TextPairDataset(Dataset):
    '''
    input:[cls]prompt[sep]text[sep]
    '''
    def __init__(self, frame):
        self.prompts = frame["prompt"].astype(str).tolist()
        self.texts = frame["text"].astype(str).tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.languages = frame["language"].astype(str).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "prompt": self.prompts[idx],
            "text": self.texts[idx],
            "label": self.labels[idx],
            "language": self.languages[idx],
        }


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a text detector")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--train-path", default=TRAIN_PATH)
    parser.add_argument("--dev-path", default=DEV_PATH)
    parser.add_argument("--official-val-path", default=VAL_PATH)
    parser.add_argument("--evasion-paths", nargs="*", default=EVASION_PATHS)
    parser.add_argument("--no-evasion", action="store_true",help="是否使用逃逸数据加入训练")
    parser.add_argument(
        "--evasion-frac",
        type=float,
        default=1.0,
        help="逃逸样本比例, e.g. 0.1/0.2/0.3 for Exp-3.",
    )
    parser.add_argument("--output-dir", default=os.path.join(CHECKPOINT_DIR, "roberta_wwm"))

    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=BATCH_SIZE * 2)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=WARMUP_RATIO)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-workers", type=int, default=0)
    fp16_group = parser.add_mutually_exclusive_group()
    fp16_group.add_argument("--fp16", dest="fp16", action="store_true")
    fp16_group.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.set_defaults(fp16=FP16)

    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument(
        "--include-dev-in-train",
        action="store_true",
        help="Use only after tuning: merge dev.csv into training and skip dev evaluation.",
    )
    return parser.parse_args()


def set_seed(seed):
    #随机种子
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _count_set(text, ranges):
    if not isinstance(text, str):
        return 0
    return sum(1 for c in text if any(lo <= c <= hi for lo, hi in ranges))


def detect_lang(text):
    if not isinstance(text, str) or len(text.strip()) < 20:
        return "unknown"
    sample = text[:1000]
    n_cjk = _count_set(sample, CJK_RANGES)
    n_cyrillic = _count_set(sample, CYRILLIC_RANGES)
    n_latin = _count_set(sample, LATIN_RANGES)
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


def read_labeled_csv(path, name):
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        print(f"[WARN] {name} not found: {path}")
        return None

    frame = pd.read_csv(path, encoding="utf-8")
    missing = REQUIRED_TRAIN_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")

    frame = frame.dropna(subset=["prompt", "text", "label"]).copy()
    frame["prompt"] = frame["prompt"].astype(str)
    frame["text"] = frame["text"].astype(str)
    frame["label"] = frame["label"].astype(int)
    frame = frame[frame["label"].isin([0, 1])]
    frame = frame[frame["text"].str.strip().str.len() > 0]
    if "language" not in frame.columns:
        frame["language"] = frame["text"].apply(detect_lang)
    frame = frame.reset_index(drop=True)
    return frame


def describe_frame(name, frame):
    labels = frame["label"].value_counts().sort_index().to_dict()
    msg = f"{name}: {len(frame)} rows | labels={labels}"
    if "language" in frame.columns:
        langs = frame["language"].value_counts().to_dict()
        msg += f" | languages={langs}"
    print(msg)


def load_data(args):
    '''
    训练：train+evasion（如果有）
    验证：dev和official val  以低的那个验证集的auc为主
    '''
    train_frames = []

    train = read_labeled_csv(args.train_path, "train")
    if train is None:
        raise FileNotFoundError(f"Training file not found: {args.train_path}")
    train_frames.append(train)
    describe_frame("train", train)

    if not args.no_evasion:
        for path in args.evasion_paths:
            evasion = read_labeled_csv(path, f"evasion:{path}")
            if evasion is not None:
                if args.evasion_frac < 0 or args.evasion_frac > 1:
                    raise ValueError("--evasion-frac must be between 0 and 1")
                if args.evasion_frac < 1.0:
                    n_sample = max(1, int(len(evasion) * args.evasion_frac))
                    evasion = evasion.sample(n=n_sample, random_state=args.seed).reset_index(drop=True)
                train_frames.append(evasion)
                describe_frame(f"evasion:{Path(path).name}", evasion)

    dev = None
    if args.include_dev_in_train:
        dev_for_train = read_labeled_csv(args.dev_path, "dev")
        if dev_for_train is not None:
            train_frames.append(dev_for_train)
            describe_frame("dev merged into train", dev_for_train)
    else:
        dev = read_labeled_csv(args.dev_path, "dev")
        if dev is not None:
            describe_frame("dev", dev)

    official_val = read_labeled_csv(args.official_val_path, "official_val")
    if official_val is not None:
        describe_frame("official_val", official_val)

    train_df = pd.concat(train_frames, ignore_index=True)
    train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    if args.max_train_samples is not None and len(train_df) > args.max_train_samples:
        train_df = train_df.sample(n=args.max_train_samples, random_state=args.seed).reset_index(drop=True)
        print(f"train capped to {len(train_df)} rows")

    if args.max_eval_samples is not None:
        if dev is not None and len(dev) > args.max_eval_samples:
            dev = dev.sample(n=args.max_eval_samples, random_state=args.seed).reset_index(drop=True)
        if official_val is not None and len(official_val) > args.max_eval_samples:
            official_val = official_val.sample(n=args.max_eval_samples, random_state=args.seed).reset_index(drop=True)

    describe_frame("final_train", train_df)
    return train_df, dev, official_val


def make_collate_fn(tokenizer, max_length):
    def collate(batch):
        prompts = [item["prompt"] for item in batch]
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        languages = [item["language"] for item in batch]
        encoded = tokenizer(
            prompts,
            texts,
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        encoded["languages"] = languages
        return encoded

    return collate


def move_to_device(batch, device):
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


def compute_metrics(y_true, y_prob, threshold=0.5):
    #性能指标计算
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }
    try:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics["auc"] = None
    return metrics


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    #eval
    model.eval()
    all_probs = []
    all_labels = []
    all_languages = []
    losses = []

    for batch in tqdm(loader, desc="eval", leave=False):
        batch = move_to_device(batch, device)
        languages = batch.pop("languages")
        outputs = model(**batch)
        probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
        all_probs.extend(probs.detach().cpu().numpy().tolist())
        all_labels.extend(batch["labels"].detach().cpu().numpy().tolist())
        all_languages.extend(languages)
        losses.append(outputs.loss.detach().cpu().item())

    metrics = compute_metrics(all_labels, all_probs, threshold)
    metrics["loss"] = float(np.mean(losses)) if losses else None
    metrics["by_language"] = {}
    for lang in sorted(set(all_languages)):
        idx = [i for i, value in enumerate(all_languages) if value == lang]
        lang_labels = [all_labels[i] for i in idx]
        lang_probs = [all_probs[i] for i in idx]
        metrics["by_language"][lang] = compute_metrics(lang_labels, lang_probs, threshold)

    model.train()
    return metrics


def save_checkpoint(model, tokenizer, output_dir, metrics, args, epoch, name):
    save_dir = Path(output_dir) / name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        "args": vars(args),
        "label_mapping": {"machine_text": 0, "human_text": 1},
        "text_prediction": "softmax(logits)[:, 1]",
    }
    with open(save_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"saved checkpoint: {save_dir}")


def select_score(dev_metrics, official_metrics):
    #按照auc筛选模型
    if official_metrics and official_metrics.get("auc") is not None:
        return official_metrics["auc"], "official_val_auc"
    if dev_metrics and dev_metrics.get("auc") is not None:
        return dev_metrics["auc"], "dev_auc"
    return None, "auc_unavailable"


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.fp16 and device.type == "cuda")
    print(f"device={device} | fp16={use_amp}")

    train_df, dev_df, official_val_df = load_data(args)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_LABELS,
    )
    model.to(device)

    collate_fn = make_collate_fn(tokenizer, args.max_length)
    train_loader = DataLoader(
        TextPairDataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    dev_loader = None
    if dev_df is not None:
        dev_loader = DataLoader(
            TextPairDataset(dev_df),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )

    official_val_loader = None
    if official_val_df is not None:
        official_val_loader = DataLoader(
            TextPairDataset(official_val_df),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    update_steps_per_epoch = int(np.ceil(len(train_loader) / args.grad_accum_steps))
    total_steps = max(1, update_steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_score = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen = 0

        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(progress, start=1):
            batch_size = batch["labels"].size(0)
            batch = move_to_device(batch, device)
            batch.pop("languages")

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(**batch)
                loss = outputs.loss / args.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.detach().cpu().item() * args.grad_accum_steps * batch_size
            seen += batch_size

            should_step = step % args.grad_accum_steps == 0 or step == len(train_loader)
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            progress.set_postfix(loss=running_loss / max(seen, 1))

        train_loss = running_loss / max(seen, 1)

        dev_metrics = evaluate(model, dev_loader, device, args.threshold) if dev_loader else None
        official_metrics = (
            evaluate(model, official_val_loader, device, args.threshold)
            if official_val_loader
            else None
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "dev": dev_metrics,
            "official_val": official_metrics,
        }
        history.append(epoch_record)

        print(json.dumps(epoch_record, ensure_ascii=False, indent=2))

        score, score_name = select_score(dev_metrics, official_metrics)
        if score is not None and score > best_score:
            best_score = score
            save_checkpoint(
                model,
                tokenizer,
                output_dir,
                {"score_name": score_name, "score": score, **epoch_record},
                args,
                epoch,
                "best",
            )

        save_checkpoint(
            model,
            tokenizer,
            output_dir,
            {"score_name": score_name, "score": score, **epoch_record},
            args,
            epoch,
            "last",
        )

        with open(output_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"training complete | best_score={best_score:.6f} | output_dir={output_dir}")


if __name__ == "__main__":
    main()
