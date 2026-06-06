import os
import argparse
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from utils.model_utils import adjust_prediction_score
from config import TEST1_PATH, RESULT_DIR, TEAM_NAME, CHECKPOINT_DIR, MAX_LENGTH, BATCH_SIZE

def get_opts():
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "--your-team-name",
        type=str,
        default=TEAM_NAME,
        help="Your team name"
    )
    arg.add_argument(
        "--data-path",
        type=str,
        help="Path to the CSV dataset",
        default=TEST1_PATH
    )
    arg.add_argument(
        "--model-type",
        type=str,
        choices=[ "your model"],
        help="Type of model to use",
        default="your model"
    )
    arg.add_argument(
        "--model-path",
        type=str,
        help="Path to trained model checkpoint",
        default=os.path.join(CHECKPOINT_DIR, "exp3_evasion_50", "best")
    )
    arg.add_argument(
        "--result-path",
        type=str,
        help="Path to save the results",
        default=RESULT_DIR
    )
    opts = arg.parse_args()
    return opts

def get_dataset(opts):
    print(f"Loading dataset from {opts.data_path}...")
    data = pd.read_csv(opts.data_path)

    # New format: prompt, text
    dataset = data[['prompt', 'text']].dropna().copy()
    print(f"Prepared dataset with {len(dataset)} prompts")

    return dataset

def get_model(opts):
    print(f"Loading detector model from {opts.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(opts.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(opts.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print("Model loaded successfully")
    return model, tokenizer, device

def run_prediction(model, dataset, model_type):
    print("Starting prediction process...")
    model, tokenizer, device = model
    prompts = dataset['prompt'].fillna("").astype(str).tolist()
    texts = dataset['text'].fillna("").astype(str).tolist()

    text_predictions = []

    start_time = pd.Timestamp.now()

    # Process texts
    print("Processing texts...")
    with torch.no_grad():
        for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="Text predictions"):
            batch_prompts = prompts[start:start + BATCH_SIZE]
            batch_texts = texts[start:start + BATCH_SIZE]
            encoded = tokenizer(
                batch_prompts,
                batch_texts,
                max_length=MAX_LENGTH,
                truncation=True,
                padding=True,
                return_tensors="pt"
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            outputs = model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
            text_predictions.extend(probs.detach().cpu().numpy().tolist())

    end_time = pd.Timestamp.now()
    processing_time = (end_time - start_time).total_seconds()

    # Create results in the requested format
    results_data = {
        'prompt': prompts,
        'text_prediction': text_predictions
    }

    # Create results dictionary
    results = {
        "predictions_data": results_data,
        "time": processing_time
    }

    print(f"Predictions completed in {processing_time:.2f} seconds")
    return results

if __name__ == "__main__":
    opts = get_opts()
    dataset = get_dataset(opts)
    model = get_model(opts)
    results = run_prediction(model, dataset, opts.model_type)

    # Save results
    os.makedirs(opts.result_path, exist_ok=True)
    writer = pd.ExcelWriter(os.path.join(opts.result_path, opts.your_team_name + ".xlsx"), engine='openpyxl')

    # Create prediction dataframe with the required columns
    prediction_frame = pd.DataFrame(
        data = results["predictions_data"]
    )

    time_frame = pd.DataFrame(
        data = {
            "Data Volume": [len(prediction_frame)],
            "Time": [results["time"]],
        }
    )

    prediction_frame.to_excel(writer, sheet_name="predictions", index=False)
    time_frame.to_excel(writer, sheet_name="time", index=False)
    writer.close()

    print(f"Results saved to {os.path.join(opts.result_path, opts.your_team_name + '.xlsx')}")
