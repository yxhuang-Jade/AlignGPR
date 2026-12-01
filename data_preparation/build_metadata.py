import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path


RESOURCES = Path(__file__).resolve().parent / "resources"
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = {name: f"{index:02d}" for index, name in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1
)}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def load_mapping(path, numeric_column, original_column, offset=0):
    result = {}
    for row in read_csv(path):
        if row.get("is_padding", "").lower() == "true":
            continue
        key = int(row[numeric_column]) + offset
        value = row[original_column]
        if key in result and result[key] != value:
            raise ValueError(f"Conflicting mapping for {key} in {path}")
        result[key] = value
    return result


def select_records(path, dataset):
    selected = {}
    dates = set()
    row_count = 0
    for row in read_csv(path):
        row_count += 1
        timestamp = dt.datetime.fromisoformat(row["UTCTimeOffset"])
        dates.add(timestamp.date())
        poi = int(row["PoiId"])
        if dataset == "NYC" and row["SplitTag"] != "train":
            continue
        previous = selected.get(poi)
        if previous is None or (
            dataset != "CA"
            and timestamp >= dt.datetime.fromisoformat(previous["UTCTimeOffset"])
        ):
            selected[poi] = row
    if not selected:
        raise ValueError(f"No eligible POI records in {path}")
    return selected, dates, row_count


def raw_utc(value):
    parts = value.split()
    if len(parts) == 6 and parts[4] == "+0000":
        return f"{parts[5]}-{MONTHS[parts[1]]}-{int(parts[2]):02d} {parts[3]}"
    parsed = dt.datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
    return parsed.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def match_tky_raw(path, selected, poi_map, category_map):
    wanted = {}
    for poi, row in selected.items():
        if poi == 0:
            continue
        if poi not in poi_map:
            raise ValueError(f"TKY POI {poi} has no original POI ID")
        timestamp = dt.datetime.fromisoformat(row["UTCTime"]).strftime("%Y-%m-%d %H:%M:%S")
        key = (poi_map[poi], timestamp)
        if key in wanted and wanted[key] != poi:
            raise ValueError(f"Ambiguous processed POI mapping for {key}")
        wanted[key] = poi
    found = {}
    with Path(path).open(encoding="latin-1", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) != 8:
                raise ValueError("TKY raw records must have eight tab-separated columns")
            key = (row[1], raw_utc(row[7]))
            poi = wanted.get(key)
            if poi is not None:
                found.setdefault(poi, set()).add(row[2])
    missing = sorted(set(wanted.values()) - set(found))
    ambiguous = sorted(poi for poi, values in found.items() if len(values) != 1)
    if missing or ambiguous:
        raise ValueError(f"TKY raw category matches: missing={missing}, ambiguous={ambiguous}")
    resolved = {poi: next(iter(values)) for poi, values in found.items()}
    for poi, original_category in resolved.items():
        encoded = int(selected[poi]["PoiCategoryId"])
        if encoded and category_map.get(encoded) != original_category:
            raise ValueError(f"TKY raw category and saved encoder disagree for POI {poi}")
    return resolved


def load_taxonomy(path):
    result = {}
    for row in read_csv(path):
        category_id = row["Category ID"].strip()
        label = row["Category Label"]
        if category_id in result and result[category_id] != label:
            raise ValueError(f"Conflicting taxonomy labels for {category_id}")
        result[category_id] = label
    return result


def build_categories(args, selected):
    category_map_path = args.category_map or args.sample.parent / "poi_category_mapping.csv"
    taxonomy = {} if args.dataset == "CA" else load_taxonomy(args.taxonomy)
    poi_map = {}
    raw_categories = {}
    if args.dataset == "NYC":
        category_map = load_mapping(category_map_path, "numeric_id", "original_id")
        rule = "latest_training_record"
    elif args.dataset == "TKY":
        category_map = load_mapping(category_map_path, "numeric_category_id", "original_category", 1)
        poi_map_path = args.poi_map or args.sample.parent / "poi_id_mapping.csv"
        poi_map = load_mapping(poi_map_path, "numeric_poi_id", "original_poi_id", 1)
        if args.raw is None:
            raise ValueError("TKY requires --raw dataset_TSMC2014_TKY.txt")
        raw_categories = match_tky_raw(args.raw, selected, poi_map, category_map)
        rule = "latest_sample_record_all_splits"
    else:
        category_map = {}
        rule = "first_sample_record"
    overrides = {}
    for row in read_csv(args.overrides):
        if row["dataset"] == args.dataset:
            poi = int(row["poi_id"])
            if poi in overrides:
                raise ValueError(f"Duplicate override for {args.dataset} POI {poi}")
            overrides[poi] = row
    output = []
    audit = []
    used_overrides = set()
    for poi, row in sorted(selected.items()):
        raw_category = ""
        source = "sample_category_name"
        legacy_padding = args.dataset in {"TKY", "CA"} and poi == 0
        if args.dataset == "CA":
            categories = ast.literal_eval(row["PoiCategoryName"])
            if not isinstance(categories, list) or not categories:
                raise ValueError(f"CA POI {poi} has no category list")
            category = categories[0]["name"]
        else:
            if args.dataset == "TKY" and not legacy_padding:
                raw_category = raw_categories[poi]
                source = "raw_poi_id_and_utc_timestamp"
            else:
                raw_category = category_map.get(int(row["PoiCategoryId"]), "")
                source = "saved_category_encoder"
            category = taxonomy.get(raw_category, "")
        reason = ""
        if poi in overrides:
            override = overrides[poi]
            if override["raw_category_id"] != raw_category or override["expected_category"] != category:
                raise ValueError(f"Override precondition failed for {args.dataset} POI {poi}")
            category = override["category"]
            reason = override["reason"]
            used_overrides.add(poi)
        if not isinstance(category, str) or not category:
            raise ValueError(f"No category label for {args.dataset} POI {poi}, raw category {raw_category}")
        output.append({"poi_id": str(poi), "category": category})
        audit.append({
            "dataset": args.dataset,
            "poi_id": str(poi),
            "sample_split": row["SplitTag"],
            "sample_time": row["UTCTimeOffset"],
            "encoded_category_id": row["PoiCategoryId"],
            "raw_poi_id": poi_map.get(poi, ""),
            "raw_category_id": raw_category,
            "category": category,
            "selection_rule": rule,
            "category_source": source,
            "is_legacy_padding": str(legacy_padding).lower(),
            "override_reason": reason,
        })
    unused = set(overrides) - used_overrides
    if unused:
        raise ValueError(f"Frozen metadata overrides have no matching POI: {sorted(unused)}")
    return output, audit, rule


def verify_rows(directory, name, rows):
    expected = list(read_csv(directory / name))
    if expected == rows:
        return True
    left = {row[next(iter(row))]: row for row in expected}
    right = {row[next(iter(row))]: row for row in rows}
    if len(left) != len(expected) or len(right) != len(rows):
        raise ValueError(f"{name} contains duplicate mapping keys")
    different = [key for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]
    if different:
        raise ValueError(f"{name} differs from the reference: keys={different[:20]}, total={len(different)}")
    return False


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("NYC", "TKY", "CA"))
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--category-map", type=Path)
    parser.add_argument("--poi-map", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--taxonomy", type=Path, default=RESOURCES / "personalization-apis-movement-sdk-categories.csv")
    parser.add_argument("--overrides", type=Path, default=RESOURCES / "metadata_overrides.csv")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--verify-dir", type=Path)
    args = parser.parse_args()
    selected, dates, sample_rows = select_records(args.sample, args.dataset)
    categories, audit, rule = build_categories(args, selected)
    weekdays = [{"time": day.isoformat(), "day_of_week": WEEKDAYS[day.weekday()]} for day in sorted(dates)]
    order_differences = []
    if args.verify_dir:
        for name, rows in (("POI_category.csv", categories), ("day_of_week_mapping.csv", weekdays)):
            if not verify_rows(args.verify_dir, name, rows):
                order_differences.append(name)
    write_csv(args.output_dir / "POI_category.csv", categories)
    write_csv(args.output_dir / "day_of_week_mapping.csv", weekdays)
    if args.audit:
        write_csv(args.audit, audit)
    report = {
        "dataset": args.dataset,
        "sample_rows": sample_rows,
        "poi_rows": len(categories),
        "date_rows": len(weekdays),
        "selection_rule": rule,
        "raw_event_matches": sum(row["category_source"] == "raw_poi_id_and_utc_timestamp" for row in audit),
        "legacy_padding_rows": [row["poi_id"] for row in audit if row["is_legacy_padding"] == "true"],
        "override_poi_ids": [row["poi_id"] for row in audit if row["override_reason"]],
        "sample_sha256": sha256(args.sample),
        "taxonomy_sha256": sha256(args.taxonomy) if args.dataset != "CA" else None,
        "reference_verified": args.verify_dir is not None,
        "reference_row_order_differences": order_differences,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
