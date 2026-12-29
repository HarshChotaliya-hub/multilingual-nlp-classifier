from pathlib import Path
import hashlib
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "applications.csv"


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def load_data(path=DEFAULT_DATA):
    frame = pd.read_csv(path, dtype={"group_id": str, "language": str, "text": str},
                        keep_default_na=False)
    required = ["group_id", "language", "label", "text"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"CSV must contain {required}")
    frame = frame[required].copy()
    for column in ["group_id", "language", "text"]:
        frame[column] = frame[column].str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"Empty {column}")
    frame["label"] = pd.to_numeric(frame["label"], errors="raise")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 or 1")
    frame["label"] = frame["label"].astype(int)
    if frame.groupby("group_id")["label"].nunique().gt(1).any():
        raise ValueError("All members of a group must have the same label")
    frame["_normalized"] = frame["text"].map(normalize_text)
    if frame.groupby("_normalized")["group_id"].nunique().gt(1).any():
        raise ValueError("Duplicate text crosses group boundaries; merge its groups")
    frame = frame.drop_duplicates(["group_id", "_normalized"]).drop(columns="_normalized")
    return frame.reset_index(drop=True)


def split_data(frame, seed=21):
    groups = frame[["group_id", "label"]].drop_duplicates().sort_values("group_id")
    train, rest = train_test_split(groups, test_size=0.4, random_state=seed,
                                   stratify=groups["label"])
    valid, test = train_test_split(rest, test_size=0.5, random_state=seed,
                                   stratify=rest["label"])
    return tuple(frame[frame.group_id.isin(part.group_id)].copy()
                 for part in (train, valid, test))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
