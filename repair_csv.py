
import csv
from pathlib import Path

folder = Path(__file__).resolve().parent
source = folder / "experiment_summary.csv"
backup = folder / "experiment_summary_backup.csv"
temporary = folder / "experiment_summary_repaired.csv"

columns = [
    "experiment_id",
    "timestamp",
    "gate_sequence",
    "total_trials",
    "heads",
    "tails",
    "heads_percentage",
    "tails_percentage",
    "theoretical_heads_percentage",
    "theoretical_tails_percentage",
    "confidence_lower_heads",
    "confidence_upper_heads",
    "fairness_drift_percentage_points",
]

if not backup.exists():
    raise FileNotFoundError(
        "Backup not found. Original file has not been changed."
    )

repaired = []
skipped = []

with source.open("r", newline="", encoding="utf-8-sig") as file:
    reader = csv.reader(file)
    header = next(reader, None)

    for line_number, row in enumerate(reader, start=2):
        if not row or not any(value.strip() for value in row):
            continue

        if len(row) == 9:
            # Older format: no theoretical probabilities or confidence interval.
            fixed = row[:8] + ["50.0", "50.0", "", "", row[8]]

        elif len(row) == 12:
            # Intermediate format: theoretical tails percentage was absent.
            fixed = (
                row[:9]
                + ["50.0"]
                + row[9:11]
                + [row[11]]
            )

        elif len(row) == 13:
            # Already in the current format.
            fixed = row

        else:
            skipped.append((line_number, len(row), row))
            continue

        repaired.append(fixed)

if skipped:
    print("Some rows have unexpected column counts:")
    for line_number, count, row in skipped:
        print(f"Line {line_number}: {count} columns: {row}")
    print("No changes made. Please share this output.")
    raise SystemExit(1)

with temporary.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(repaired)

# Validate the repaired file before replacing the original.
with temporary.open("r", newline="", encoding="utf-8") as file:
    check = list(csv.reader(file))

assert check[0] == columns
assert all(len(row) == len(columns) for row in check[1:])

temporary.replace(source)

print("CSV repair successful!")
print("Experiments preserved:", len(repaired))
print("Columns per experiment:", len(columns))
print("Backup preserved:", backup)
