import argparse
from pathlib import Path

import pandas as pd

from .data import DEFAULT_DATA, ROOT, load_data
from .inference import Predictor


def audit(data_path=DEFAULT_DATA, artifacts=ROOT / "artifacts"):
    artifacts = Path(artifacts)
    from .data import file_sha256
    import json
    report = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    if file_sha256(data_path) != report["data_sha256"]:
        raise ValueError("Data hash differs from the training report")
    frame = load_data(data_path)
    manifest = pd.read_csv(artifacts / "split_manifest.csv", dtype={"group_id": str})
    test_ids = set(manifest.loc[manifest.split.eq("test"), "group_id"])
    test = frame[frame.group_id.isin(test_ids)].copy()
    predictor = Predictor(artifacts / "model.joblib")
    results = [predictor.predict(text) for text in test.text]
    test["predicted_label"] = [int(r["label"] == "relevant") for r in results]
    test["score"] = [r["score"] for r in results]
    errors = test[test.label.ne(test.predicted_label)]
    errors.to_csv(artifacts / "test_errors.csv", index=False)
    return errors


def main():
    parser = argparse.ArgumentParser(description="Export held-out errors for review")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    errors = audit(args.data, args.artifacts)
    print(f"Exported {len(errors)} errors to {args.artifacts / 'test_errors.csv'}")


if __name__ == "__main__":
    main()
