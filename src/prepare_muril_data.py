
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

label2id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

id2label = {
    0: "negative",
    1: "neutral",
    2: "positive"
}


def prepare_dataset(file_path):

    df = pd.read_csv(file_path)

    # MuRIL will use original text, not cleaned_text.
    df = df.dropna(subset=["text", "label"]).copy()

    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].str.lower().str.strip()

    unknown_labels = set(df["label"].unique()) - set(label2id)

    if unknown_labels:
        raise ValueError(
            f"Unexpected labels: {unknown_labels}"
        )

    df["label_id"] = df["label"].map(label2id)

    print(f"\nFile: {file_path.name}")
    print("Shape:", df.shape)

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nNumerical label distribution:")
    print(df["label_id"].value_counts().sort_index())

    print("\nSample:")
    print(df[["text", "label", "label_id"]].head())

    return df


train_df = prepare_dataset(DATA_DIR / "train.csv")
dev_df = prepare_dataset(DATA_DIR / "dev.csv")

print("\nTraining examples:", len(train_df))
print("Development examples:", len(dev_df))

print("\nLabel mapping:", label2id)
print("\nMuRIL dataset preparation check completed!")
