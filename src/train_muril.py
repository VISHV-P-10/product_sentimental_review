
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed
)


MODEL_NAME = "google/muril-base-cased"

LABEL2ID = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

ID2LABEL = {value: key for key, value in LABEL2ID.items()}

CLASS_NAMES = ["negative", "neutral", "positive"]



# 1. Custom PyTorch dataset


class SentimentDataset(Dataset):

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length
        )

        encoding["labels"] = self.labels[index]

        return encoding


# 2. Evaluation metrics


def compute_metrics(eval_prediction):

    logits = eval_prediction.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    labels = eval_prediction.label_ids
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "macro_f1": float(f1)
    }


# 3. Load and validate dataset


def load_data(file_path):

    df = pd.read_csv(file_path)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(f"Missing columns in {file_path}")

    if df[["text", "label"]].isna().any().any():
        raise ValueError(f"Missing text or labels in {file_path}")

    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    unknown = set(df["label"]) - set(LABEL2ID)

    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")

    df["label_id"] = df["label"].map(LABEL2ID)

    return df



# 4. Train model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None
    )

    args = parser.parse_args()

    set_seed(42)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("GPU available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    train_df = load_data(data_dir / "train.csv")
    dev_df = load_data(data_dir / "dev.csv")

    print("Full training rows:", len(train_df))
    print("Full development rows:", len(dev_df))

    # Small run to verify training works.
    if args.smoke_test:
        train_df = train_df.groupby(
            "label",
            group_keys=False
        ).sample(n=24, random_state=42)

        dev_df = dev_df.groupby(
            "label",
            group_keys=False
        ).sample(n=16, random_state=42)

        print("SMOKE TEST MODE ENABLED")

    print("Training rows used:", len(train_df))
    print("Development rows used:", len(dev_df))

    
    # Tokenizer and dataset
    

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = SentimentDataset(
        train_df["text"].tolist(),
        train_df["label_id"].tolist(),
        tokenizer
    )

    dev_dataset = SentimentDataset(
        dev_df["text"].tolist(),
        dev_df["label_id"].tolist(),
        tokenizer
    )

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )


    # Classification model
 

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        label2id=LABEL2ID,
        id2label=ID2LABEL
    )

    print("Model loaded successfully!")

    # Training arguments
    

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),

        num_train_epochs=3,

        learning_rate=2e-5,
        weight_decay=0.01,
        # Transformers 5.x: float values represent a ratio
        warmup_steps=0.1,

        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,

        gradient_accumulation_steps=2,

        fp16=torch.cuda.is_available(),
        bf16=False,

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,

        save_total_limit=2,

        logging_strategy="steps",
        logging_steps=50,

        report_to="none",

        seed=42,

        # Limit the smoke test to 8 optimizer steps
        max_steps=8 if args.smoke_test else -1,

        # this save safetensoers in new transfoerms anymore
        # save_safetensors=True
    )


    # Hugging Face Trainer
   

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics
    )

    print("\nStarting training...")

    trainer.train(
        resume_from_checkpoint=args.resume
    )

    # Final evaluation using best checkpoint
   

    metrics = trainer.evaluate()

    print("\nDevelopment metrics:")
    print(metrics)

    predictions_output = trainer.predict(dev_dataset)

    logits = predictions_output.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    predicted_ids = np.argmax(logits, axis=-1)
    actual_ids = dev_df["label_id"].to_numpy()

    report = classification_report(
        actual_ids,
        predicted_ids,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print("\nClassification report:")
    print(report)

    cm = confusion_matrix(
        actual_ids,
        predicted_ids,
        labels=[0, 1, 2]
    )

    # --------------------------------------------
    # Save results and model
    # --------------------------------------------

    results_dir = output_dir / "results"
    final_model_dir = output_dir / "final_model"

    results_dir.mkdir(parents=True, exist_ok=True)

    with open(
        results_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    with open(
        results_dir / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(results_dir / "confusion_matrix.csv")

    pd.DataFrame({
        "text": dev_df["text"].tolist(),
        "actual": dev_df["label"].tolist(),
        "predicted": [
            ID2LABEL[int(label)] for label in predicted_ids
        ]
    }).to_csv(
        results_dir / "predictions.csv",
        index=False
    )

    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    print("\nBest checkpoint:", trainer.state.best_model_checkpoint)
    print("Final model saved:", final_model_dir)
    print("Results saved:", results_dir)
    print("\nDay 5 training completed!")


if __name__ == "__main__":
    main()
