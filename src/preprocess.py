"""
preprocess.py
Loads the IMDB Dataset.csv (from Kaggle: "IMDB Dataset of 50K Movie Reviews")
and cleans the review text for downstream modeling.

Expected input: data/IMDB Dataset.csv with columns ['review', 'sentiment']
Download from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
Place the CSV in the data/ folder before running.
"""



import re
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def clean_text(text: str) -> str:
    """Lowercase, strip HTML tags, punctuation, and extra whitespace."""
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)          # IMDB reviews contain <br /> tags
    text = re.sub(r"<.*?>", " ", text)               # any other HTML
    text = re.sub(r"http\S+|www\.\S+", " ", text)     # URLs
    text = re.sub(r"[^a-z\s]", " ", text)             # keep letters only
    text = re.sub(r"\s+", " ", text).strip()          # collapse whitespace
    return text


def load_and_clean(csv_path: str = "/home/oliver/imdb_nlp/data/IMDB Dataset.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset="review").reset_index(drop=True)
    df["clean_review"] = df["review"].apply(clean_text)
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})
    return df[["clean_review", "label"]]


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], df["label"],
        test_size=test_size, random_state=RANDOM_STATE, stratify=df["label"]
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = load_and_clean()
    print(f"Loaded {len(df)} reviews after de-duplication.")
    print(df["label"].value_counts())
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
