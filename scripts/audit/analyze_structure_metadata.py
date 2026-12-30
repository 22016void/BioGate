"""Report aggregate confidence statistics without modifying input metadata."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

METRICS = ("mean_plddt", "ptm", "pae_mean")


def analyze(metadata):
    successful = {}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"Entry", "prediction_status", *METRICS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing required metadata columns")
        for index, row in enumerate(reader):
            if row["prediction_status"].strip().lower() == "predicted":
                successful[row["Entry"].strip() or index] = row
    summary = {"predicted": len(successful)}
    for metric in METRICS:
        values = []
        for row in successful.values():
            try:
                number = float(row[metric])
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                values.append(number)
        summary[metric] = {
            "valid_count": len(values),
            "missing_or_nonfinite": len(successful) - len(values),
            "mean": mean(values) if values else None,
            "median": median(values) if values else None,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    print(json.dumps(analyze(parser.parse_args().metadata), indent=2))
