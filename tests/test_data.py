"""Integrity checks for the processed 2015–2025 OSHA snapshot."""
import csv
import json
import unittest
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
SPLITS = {"train": (2015, 2022, 78525), "val": (2023, 2023, 8887), "test": (2024, 2025, 18532)}


class DataIntegrity(unittest.TestCase):
    def test_processed_reports(self):
        labels = json.loads((DATA / "label_map.json").read_text(encoding="utf-8"))
        self.assertEqual([entry["label"] for entry in labels], list(range(7)))
        self.assertEqual([entry["oiics_division"] for entry in labels], list("1234567"))

        seen = {}
        for split, (first, last, expected) in SPLITS.items():
            with (DATA / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
                count = 0
                for count, row in enumerate(csv.DictReader(stream), start=1):
                    location = f"{split}.csv record {count}"
                    self.assertTrue(first <= int(row["year"]) <= last, location)
                    key = " ".join(row["text"].lower().split())
                    self.assertTrue(key, location)
                    if key in seen:
                        self.fail(f"{location} duplicates {seen[key]}")
                    seen[key] = location

                    label = int(row["label"])
                    self.assertIn(label, range(7), location)
                    self.assertEqual(row["event_code"][:1], labels[label]["oiics_division"], location)
                    self.assertEqual(row["label_name"], labels[label]["name"], location)
                self.assertEqual(count, expected, split)
