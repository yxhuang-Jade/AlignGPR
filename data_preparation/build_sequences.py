import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict, deque
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd


OUTPUT_COLUMNS = [
    "uid", "pids", "times", "categorys", "target", "target_time", "target_category"
]
SAMPLE_COLUMNS = [
    "UserId", "PoiId", "UTCTimeOffset", "pseudo_session_trajectory_id", "SplitTag"
]
OUTPUT_FILES = ("train.csv", "valid.csv", "test_50.csv", "test_300.csv")


def read_table(path, required):
    frame = pd.read_csv(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    return frame


def read_row_order(path):
    if path is None:
        return None
    orders = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["file", "row_sha256"]:
            raise ValueError("The row-order CSV must have columns file,row_sha256")
        for row in reader:
            name = row["file"]
            digest = row["row_sha256"]
            if name not in OUTPUT_FILES:
                raise ValueError(f"Unknown file in row-order CSV: {name}")
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("The row-order CSV contains an invalid SHA-256 value")
            orders[name].append(digest)
    if set(orders) != set(OUTPUT_FILES):
        raise ValueError("The row-order CSV must include all four sequence files")
    return orders


def restore_row_order(frame, expected_hashes, name):
    hashes = [
        hashlib.sha256(
            json.dumps([str(value) for value in row], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for row in frame.itertuples(index=False, name=None)
    ]
    actual_counts = Counter(hashes)
    expected_counts = Counter(expected_hashes)
    if actual_counts != expected_counts:
        missing = sum((expected_counts - actual_counts).values())
        extra = sum((actual_counts - expected_counts).values())
        raise ValueError(f"Row-order content mismatch for {name}: {missing} missing and {extra} extra rows")
    positions = defaultdict(deque)
    for index, digest in enumerate(hashes):
        positions[digest].append(index)
    indices = [positions[digest].popleft() for digest in expected_hashes]
    return frame.iloc[indices].reset_index(drop=True)


def build_sequences(sample_path, categories_path, dates_path, output_dir, with_counts=False, row_order_path=None):
    row_orders = read_row_order(row_order_path)
    sample = read_table(sample_path, SAMPLE_COLUMNS)
    categories = read_table(categories_path, ["poi_id", "category"])
    dates = read_table(dates_path, ["time", "day_of_week"])
    unknown_tags = set(sample["SplitTag"].dropna()) - {"train", "validation", "test"}
    if unknown_tags or sample["SplitTag"].isna().any():
        raise ValueError("SplitTag must contain only train, validation, and test")
    if categories["poi_id"].isna().any() or categories["poi_id"].duplicated().any():
        raise ValueError("The category table must have nonempty, unique poi_id values")
    if categories["category"].isna().any() or categories["category"].astype(str).str.strip().eq("").any():
        raise ValueError("The category table contains empty category values")
    poi_to_category = dict(zip(categories["poi_id"], categories["category"]))
    date_to_weekday = dict(zip(dates["time"], dates["day_of_week"]))
    sample["UTCTimeOffset"] = pd.to_datetime(sample["UTCTimeOffset"])
    sample = sample.sort_values(["UserId", "UTCTimeOffset"]).reset_index(drop=True)
    training = sample[sample["SplitTag"] == "train"]
    training_users = set(training["UserId"].unique())
    training_pois = set(training["PoiId"].unique())
    sample = sample[
        sample["UserId"].isin(training_users) & sample["PoiId"].isin(training_pois)
    ].copy()
    sample = sample.sort_values(["UserId", "UTCTimeOffset"]).reset_index(drop=True)
    missing_pois = set(sample["PoiId"].unique()) - set(poi_to_category)
    if missing_pois:
        raise ValueError(f"The category table is missing {len(missing_pois)} retained POIs")
    output_rows = {name: [] for name in OUTPUT_FILES}
    poi_user_counts = defaultdict(Counter)

    @lru_cache(maxsize=None)
    def format_time(timestamp):
        date_part, time_part = timestamp.split(" ")
        weekday = date_to_weekday.get(date_part)
        if weekday is None:
            weekday = datetime.strptime(date_part, "%Y-%m-%d").strftime("%A")
        day_type = "Weekend" if weekday in ("Saturday", "Sunday") else "Weekday"
        return f"{date_part} {day_type} {time_part[:5]}"

    def make_row(uid, sequence):
        pois = sequence["PoiId"].tolist()
        times = sequence["UTCTimeOffset"].astype(str).tolist()
        target = pois[-1]
        pids = pois[:-1]
        pids_text = "[" + ", ".join(str(pid) for pid in pids) + "]"
        times_text = "[" + ", ".join(f'"{format_time(t)}"' for t in times[:-1]) + "]"
        category_text = "[" + ", ".join(f'"{poi_to_category.get(pid, "")}"' for pid in pids) + "]"
        return [
            uid, pids_text, times_text, category_text, target,
            format_time(times[-1]), poi_to_category.get(target, "")
        ]

    user_groups = sample.groupby("UserId", sort=False)
    user_total = len(user_groups)
    print(f"Retained {len(sample)} check-ins for {user_total} users", flush=True)
    for user_number, (uid, user_frame) in enumerate(user_groups, 1):
        user_frame = user_frame.sort_values("UTCTimeOffset").reset_index(drop=True)
        for (_, split_tag), trajectory in user_frame.groupby(
            ["pseudo_session_trajectory_id", "SplitTag"], sort=False
        ):
            trajectory = trajectory.sort_values("UTCTimeOffset").reset_index(drop=True)
            start_time = trajectory["UTCTimeOffset"].iloc[0]
            history = user_frame[user_frame["UTCTimeOffset"] < start_time].copy()
            merged = pd.concat([history, trajectory.copy()], axis=0).sort_values("UTCTimeOffset")
            if split_tag == "train":
                sequence = merged.iloc[-50:].reset_index(drop=True)
                output_rows["train.csv"].append(make_row(uid, sequence))
                if with_counts:
                    for pid in sequence["PoiId"].iloc[:-1]:
                        poi_user_counts[pid][uid] += 1
            elif split_tag == "validation":
                sequence = merged.iloc[-50:].reset_index(drop=True)
                output_rows["valid.csv"].append(make_row(uid, sequence))
            elif split_tag == "test":
                for limit in (50, 300):
                    sequence = merged.iloc[-limit:].reset_index(drop=True)
                    output_rows[f"test_{limit}.csv"].append(make_row(uid, sequence))
        if user_number % 250 == 0 or user_number == user_total:
            print(f"Processed {user_number}/{user_total} users", flush=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, rows in output_rows.items():
        frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        frame.sort_values("uid", inplace=True)
        if row_orders is not None:
            frame = restore_row_order(frame, row_orders[name], name)
            print(f"Restored supplied row order for {name}", flush=True)
        frame.to_csv(output_dir / name, index=False, lineterminator="\n")
        summary[name] = len(frame)
        print(f"Wrote {name}: {len(frame)} rows", flush=True)
    if with_counts:
        rows = []
        for poi in sorted(poi_user_counts):
            users = sorted(poi_user_counts[poi].items(), key=lambda item: (-item[1], item[0]))
            rows.append([
                poi,
                ",".join(str(uid) for uid, _ in users),
                ",".join(str(count) for _, count in users),
            ])
        pd.DataFrame(rows, columns=["poi_id", "user_ids", "counts"]).to_csv(
            output_dir / "poi_user_counts.csv", index=False, lineterminator="\n"
        )
        summary["poi_user_counts.csv"] = len(rows)
        print(f"Wrote poi_user_counts.csv: {len(rows)} POIs", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Build the archived 50/300 recommendation sequences from a labeled sample CSV."
    )
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--dates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--poi-user-counts", action="store_true")
    parser.add_argument("--row-order", type=Path)
    args = parser.parse_args()
    build_sequences(
        args.sample, args.categories, args.dates, args.output_dir, args.poi_user_counts, args.row_order
    )


if __name__ == "__main__":
    main()
