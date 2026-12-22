"""Combine DSSAT candidate results into one row per nitrogen schedule."""

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED_COLUMNS = {"schedule_doy", "total_n", "num_applications", "mean_yield"}


def load_candidates(raw_folder):
    yields_by_schedule = {}
    files_used = 0
    rows_read = 0

    for path in sorted(raw_folder.rglob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
                print(f"Skipped {path.relative_to(raw_folder)} (different columns)")
                continue

            count = 0
            for row in reader:
                try:
                    schedule = tuple(sorted(
                        (int(day), int(amount))
                        for day, amount in json.loads(row["schedule_doy"])
                    ))
                    mean_yield = float(row["mean_yield"])
                    if (len(schedule) != int(row["num_applications"])
                            or sum(amount for _, amount in schedule) != int(row["total_n"])
                            or not math.isfinite(mean_yield)):
                        raise ValueError("Inconsistent schedule or invalid mean yield")

                    previous_yield = yields_by_schedule.setdefault(schedule, mean_yield)
                    if not math.isclose(previous_yield, mean_yield, rel_tol=0, abs_tol=1e-6):
                        raise ValueError(
                            f"The same schedule has conflicting yields "
                            f"({previous_yield} and {mean_yield} kg/ha). "
                            "Check whether the runs used the same DSSAT setup."
                        )
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{path}:{reader.line_num}: {error}") from error
                count += 1

            if count:
                files_used += 1
                rows_read += count
            print(f"{path.relative_to(raw_folder)}: {count:,} candidate rows")

    if not yields_by_schedule:
        raise ValueError(f"No candidate rows found in {raw_folder}")

    print(f"Files used: {files_used} | Rows read: {rows_read:,} | "
          f"Duplicates removed: {rows_read - len(yields_by_schedule):,}")
    return yields_by_schedule


def write_dataset(path, yields_by_schedule):
    slots = max(8, max(map(len, yields_by_schedule)))
    fieldnames = ["total_n", "num_applications"]
    for index in range(1, slots + 1):
        fieldnames.extend([f"day_{index}", f"n_{index}"])
    fieldnames.append("mean_yield")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(fieldnames)
        for schedule, mean_yield in sorted(yields_by_schedule.items()):
            total_n = sum(amount for _, amount in schedule)
            padded_schedule = schedule + ((0, 0),) * (slots - len(schedule))
            applications = [value for pair in padded_schedule for value in pair]
            writer.writerow([total_n, len(schedule), *applications, mean_yield])

    print(f"Saved {len(yields_by_schedule):,} unique schedules to {path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data" / "processed" / "maize_surrogate_all.csv"
    )
    args = parser.parse_args()
    try:
        candidates = load_candidates(args.raw)
        write_dataset(args.output, candidates)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
