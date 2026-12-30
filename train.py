"""Train, tune, evaluate and save a movie review classifier in one run."""

from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from api._review_features import option_c
from data import load_dataset

ROOT = Path(__file__).resolve().parent
LABELS = ["Negative", "Neutral", "Positive"]


def split_reviews(reviews):
    # data.py has already cleaned the text and assigned labels from ratings.
    reviews = reviews.assign(normalized=reviews["text"].map(option_c))
    train, test = train_test_split(
        reviews, test_size=0.20, stratify=reviews["label"], random_state=42
    )

    # Option C can make different phrases identical. Keep each normalized
    # review once and prevent the same text from appearing in both sets.
    train = train.drop_duplicates("normalized")
    test = test.drop_duplicates("normalized")
    test = test[~test["normalized"].isin(train["normalized"])]
    return train, test


def tune_model(train):
    # The pipeline learns a new TF-IDF vocabulary inside each training fold.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=option_c, ngram_range=(1, 2), min_df=2, stop_words="english"
        )),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )),
    ])

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        pipeline,
        param_grid={"clf__C": [0.1, 1, 10]},
        cv=folds,
        scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
        refit="macro_f1",
        error_score="raise",
    )
    # Use the original cleaned text. The vectorizer applies Option C itself.
    search.fit(train["text"], train["label"])
    return search


def main():
    print("Loading reviews from Supabase ...", flush=True)
    reviews = load_dataset()
    train, test = split_reviews(reviews)
    if test.empty or set(train["label"]) != set(LABELS) or train["label"].value_counts().min() < 5:
        raise ValueError("Check for an empty test set or fewer than five training reviews per class.")

    print(f"Train: {len(train)}   Test: {len(test)}")
    print("Testing three C values using five folds ...", flush=True)
    search = tune_model(train)
    # GridSearchCV has refitted the selected classifier on all training rows.
    model = search.best_estimator_
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(train["text"], train["label"])

    # Evaluate on the held-out data only after model selection.
    truth = test["label"]
    predictions = model.predict(test["text"])
    baseline_predictions = baseline.predict(test["text"])
    cv_accuracy = search.cv_results_["mean_test_accuracy"][search.best_index_]
    test_f1 = f1_score(truth, predictions, labels=LABELS, average="macro", zero_division=0)
    report = "\n".join([
        f"Training reviews: {len(train)}   Test reviews: {len(test)}",
        f"Best C: {search.best_params_['clf__C']}",
        f"Mean CV macro F1: {search.best_score_:.4f}",
        f"Mean CV accuracy: {cv_accuracy:.2%}",
        "",
        "Held-out test results",
        f"Baseline accuracy: {accuracy_score(truth, baseline_predictions):.2%}",
        f"Model accuracy: {accuracy_score(truth, predictions):.2%}",
        f"Macro F1: {test_f1:.4f}",
        classification_report(truth, predictions, labels=LABELS, digits=3, zero_division=0),
    ])
    print(report)

    # Save a new run separately so the website keeps its tested model.
    run = ROOT / "training_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True, exist_ok=False)
    (run / "results.txt").write_text(report, encoding="utf-8")
    display = ConfusionMatrixDisplay.from_predictions(
        truth, predictions, labels=LABELS, cmap="Blues", values_format="d"
    )
    display.ax_.set_title("Movie review sentiment on the held-out test set")
    display.figure_.savefig(run / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(display.figure_)
    joblib.dump(model, run / "model.joblib", compress=3)
    print(f"Saved model, report and chart in {run}")


if __name__ == "__main__":
    main()
