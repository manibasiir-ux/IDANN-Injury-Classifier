"""Turn the raw OSHA Severe Injury Reports CSV into train / val / test CSVs.

What this script does (and deliberately does NOT do):
  - keeps only the narrative text and the OIICS event code (no employer data)
  - target = OIICS event *division* = first digit of the `Event` code
  - drops division 9 ("Nonclassifiable")
  - removes duplicate narratives across the WHOLE dataset before splitting,
    so the same text can never appear in two splits
  - splits by event year: train <= 2022, val = 2023, test >= 2024
  - does NOT clean or standardize the text: that is part of the model
    (TextVectorization) in notebooks/injury_coder.ipynb
  - does NOT shuffle: shuffling belongs in the tf.data pipeline

Usage:
    python src/injury_coder/prepare_data.py \
        --raw data/raw/January2015toDecember2025.csv --out data/processed
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

DIVISIONS = {
    "1": "Violence and other injuries by persons or animals",
    "2": "Transportation incidents",
    "3": "Fires and explosions",
    "4": "Falls, slips, trips",
    "5": "Exposure to harmful substances or environments",
    "6": "Contact with objects and equipment",
    "7": "Overexertion and bodily reaction",
}
DROP_DIVISIONS = {"9"}  # Nonclassifiable
TRAIN_LAST_YEAR = 2022
VAL_YEAR = 2023
TEST_FIRST_YEAR = 2024

RAW_COLUMNS = {"ID": "id", "EventDate": "event_date", "Final Narrative": "text", "Event": "event_code"}


def dedup_key(text: str) -> str:
    """Key used only to detect duplicates: lowercase, collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=list(RAW_COLUMNS), dtype=str, keep_default_na=False)
    df = df.rename(columns=RAW_COLUMNS)
    df["text"] = df["text"].str.strip()
    df["event_code"] = df["event_code"].str.strip()
    df["date"] = pd.to_datetime(df["event_date"], format="%m/%d/%Y")
    df["year"] = df["date"].dt.year
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = {"raw_rows": len(df)}

    df = df[(df["text"] != "") & (df["event_code"] != "")].copy()
    stats["after_drop_empty"] = len(df)

    df["division"] = df["event_code"].str[0]
    unknown = set(df["division"]) - set(DIVISIONS) - DROP_DIVISIONS
    if unknown:
        raise ValueError(f"Unexpected event divisions: {sorted(unknown)}")
    stats["dropped_nonclassifiable"] = int(df["division"].isin(DROP_DIVISIONS).sum())
    df = df[~df["division"].isin(DROP_DIVISIONS)].copy()

    # Duplicates: drop every copy if the copies disagree on the label,
    # otherwise keep the earliest one (so it lands in the earliest split).
    df["key"] = df["text"].map(dedup_key)
    n_labels = df.groupby("key")["division"].transform("nunique")
    stats["dropped_conflicting_duplicates"] = int((n_labels > 1).sum())
    df = df[n_labels == 1]
    df = df.sort_values(["date", "id"], kind="stable")
    before = len(df)
    df = df.drop_duplicates("key", keep="first")
    stats["dropped_exact_duplicates"] = before - len(df)
    stats["clean_rows"] = len(df)
    return df, stats


def split_by_year(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    splits = {
        "train": df[df["year"] <= TRAIN_LAST_YEAR],
        "val": df[df["year"] == VAL_YEAR],
        "test": df[df["year"] >= TEST_FIRST_YEAR],
    }
    # Safety checks: no row lost, no text shared between splits.
    assert sum(len(s) for s in splits.values()) == len(df), "rows lost in split"
    keys = {name: set(s["key"]) for name, s in splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = keys[a] & keys[b]
        assert not overlap, f"{len(overlap)} narratives shared between {a} and {b}"
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/January2015toDecember2025.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    df, stats = clean(load_raw(args.raw))
    codes = sorted(DIVISIONS)  # label index = position in this sorted list
    label_index = {code: i for i, code in enumerate(codes)}
    df["label"] = df["division"].map(label_index)
    df["label_name"] = df["division"].map(DIVISIONS)

    args.out.mkdir(parents=True, exist_ok=True)
    out_cols = ["id", "year", "text", "label", "label_name", "event_code"]
    summary = {"cleaning": stats, "splits": {}}
    for name, part in split_by_year(df).items():
        part[out_cols].to_csv(args.out / f"{name}.csv", index=False)
        counts = part["label"].value_counts().sort_index()
        summary["splits"][name] = {
            "rows": len(part),
            "years": [int(part["year"].min()), int(part["year"].max())],
            "per_class": {int(k): int(v) for k, v in counts.items()},
        }

    label_map = [{"label": i, "oiics_division": c, "name": DIVISIONS[c]} for c, i in label_index.items()]
    (args.out / "label_map.json").write_text(json.dumps(label_map, indent=2))
    (args.out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
