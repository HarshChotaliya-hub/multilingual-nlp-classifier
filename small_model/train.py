import argparse
import json
from pathlib import Path

import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.pipeline import FeatureUnion, Pipeline

from .data import DEFAULT_DATA, ROOT, file_sha256, load_data, split_data


def make_model(kind, c, seed):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                           min_df=2)
    if kind == "word":
        features = word
    elif kind == "char":
        features = char
    elif kind == "word_char":
        features = FeatureUnion([("word", word), ("char", char)])
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    return Pipeline([("features", features),
                     ("classifier", LogisticRegression(C=c, max_iter=2000,
                                                       random_state=seed))])


def metrics(y, predictions):
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, labels=[0, 1], average="macro",
                                  zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
        "classes": classification_report(y, predictions, labels=[0, 1],
                                         output_dict=True, zero_division=0),
    }


def evaluate(model, frame):
    predictions = model.predict(frame.text)
    result = metrics(frame.label, predictions)
    result["by_language"] = {}
    for language in sorted(frame.language.unique()):
        mask = frame.language.eq(language).to_numpy()
        result["by_language"][language] = metrics(frame.label.to_numpy()[mask],
                                                  predictions[mask])
    return result


def train(data_path=DEFAULT_DATA, output_dir=ROOT / "artifacts", seed=21):
    frame = load_data(data_path)
    train_set, valid_set, test_set = split_data(frame, seed)
    candidates = []
    best = None
    for kind in ("word", "char", "word_char"):
        for c in (0.5, 2.0):
            model = make_model(kind, c, seed)
            model.fit(train_set.text, train_set.label)
            score = float(f1_score(valid_set.label, model.predict(valid_set.text),
                                   average="macro", labels=[0, 1], zero_division=0))
            candidate = {"kind": kind, "C": c, "validation_macro_f1": score}
            candidates.append(candidate)
            if best is None or score > best["validation_macro_f1"]:
                best = candidate

    # Refit the selected configuration on all development data.
    import pandas as pd
    development = pd.concat([train_set, valid_set], ignore_index=True)
    model = make_model(best["kind"], best["C"], seed)
    model.fit(development.text, development.label)
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(development.text.to_numpy().reshape(-1, 1), development.label)
    baseline_predictions = baseline.predict(test_set.text.to_numpy().reshape(-1, 1))
    report = {
        "seed": seed,
        "data_sha256": file_sha256(data_path),
        "sklearn_version": sklearn.__version__,
        "split_rows": {name: len(part) for name, part in
                       [("train", train_set), ("validation", valid_set), ("test", test_set)]},
        "split_groups": {name: int(part.group_id.nunique()) for name, part in
                         [("train", train_set), ("validation", valid_set), ("test", test_set)]},
        "candidates": candidates,
        "selected": best,
        "test": evaluate(model, test_set),
        "baseline_test": metrics(test_set.label, baseline_predictions),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "labels": {0: "not_relevant", 1: "relevant"},
                 "sklearn_version": sklearn.__version__}, output_dir / "model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = pd.concat([part[["group_id"]].drop_duplicates().assign(split=name)
                          for name, part in [("train", train_set), ("validation", valid_set),
                                             ("test", test_set)]])
    manifest.sort_values("group_id").to_csv(output_dir / "split_manifest.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the relevance classifier")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    report = train(args.data, args.output, args.seed)
    print(json.dumps({key: report[key] for key in
                      ("split_rows", "selected", "test", "baseline_test")}, indent=2))


if __name__ == "__main__":
    main()
