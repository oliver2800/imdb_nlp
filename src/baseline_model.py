"""
Classical ML baseline: TF-IDF vectorization + Logistic Regression.
Run this first to get a fast, interpretable benchmark before the LSTM.
"""

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

from preprocess import load_and_clean, split_data


def train_baseline(X_train, X_test, y_train, y_test, model_type="logreg"):
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),   # unigrams + bigrams
        min_df=5,
        max_df=0.9
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    if model_type == "logreg":
        model = LogisticRegression(max_iter=1000, C=1.0)
    elif model_type == "svm":
        model = LinearSVC()
    else:
        raise ValueError("model_type must be 'logreg' or 'svm'")

    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    print(f"\n=== {model_type.upper()} Results ===")
    for k, v in metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["negative", "positive"]))

    return model, vectorizer, metrics


if __name__ == "__main__":
    df = load_and_clean()
    X_train, X_test, y_train, y_test = split_data(df)

    model, vectorizer, metrics = train_baseline(X_train, X_test, y_train, y_test, model_type="logreg")

    # Save artifacts for reuse / demo
    joblib.dump(model, "baseline_logreg.joblib")
    joblib.dump(vectorizer, "tfidf_vectorizer.joblib")
    print("\nSaved model and vectorizer to disk.")
