"""Fit the OSHA B0 baseline and report validation metrics only.

Run from the project root with Python 3.13:
    python src/injury_coder/baseline.py
"""
import csv
import json
import platform
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, top_k_accuracy_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"


def read_split(name, years, names):
    texts, labels = [], []
    with (DATA / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            label = int(row["label"])
            if int(row["year"]) not in years or not 0 <= label < len(names):
                raise ValueError(f"Unexpected year or label in {name}")
            if names[label] != row["label_name"] or not row["text"].strip():
                raise ValueError(f"Invalid label mapping or blank report in {name}")
            texts.append(row["text"])
            labels.append(label)
    return texts, np.asarray(labels)


def main():
    mapping = json.loads((DATA / "label_map.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in sorted(mapping, key=lambda x: x["label"])]
    train, y_train = read_split("train", range(2015, 2023), names)
    val, y_val = read_split("val", {2023}, names)
    train_keys = {" ".join(t.lower().split()) for t in train}
    if any(" ".join(t.lower().split()) in train_keys for t in val):
        raise ValueError("Shared training and validation narrative")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                                 min_df=2, sublinear_tf=True)
    classifier = LogisticRegression(class_weight="balanced", solver="lbfgs",
                                    C=1.0, max_iter=1000, random_state=42)
    pipeline = Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
    print(f"Fitting on {len(train):,} reports", flush=True)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        start = perf_counter()
        pipeline.fit(train, y_train)
        elapsed = perf_counter() - start
        scores = pipeline.predict_proba(val)
    classes = classifier.classes_
    predicted = classes[scores.argmax(axis=1)]
    report = classification_report(y_val, predicted, labels=classes,
                                   target_names=names, output_dict=True, zero_division=0)
    terms = vectorizer.get_feature_names_out()
    results = {
        "experiment": "B0, word TF-IDF and balanced logistic regression",
        "train_years": [2015, 2022], "validation_year": 2023,
        "train_rows": len(train), "validation_rows": len(val),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "features": len(terms), "fit_seconds": elapsed,
        "iterations": classifier.n_iter_.tolist(),
        "top_2_accuracy": float(top_k_accuracy_score(y_val, scores, k=2, labels=classes)),
        "report": report, "class_order": names,
        "confusion_matrix_true_rows": confusion_matrix(y_val, predicted, labels=classes).tolist(),
        "highest_positive_coefficients": {
            names[i]: terms[weights.argsort()[-10:][::-1]].tolist()
            for i, weights in zip(classes, classifier.coef_)
        },
    }
    out = ROOT / "results" / "baseline_validation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(classification_report(y_val, predicted, target_names=names, digits=4))
    print(f"Top-2 accuracy {results['top_2_accuracy']:.4f}, saved to {out}")


if __name__ == "__main__":
    main()
