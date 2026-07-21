import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert generated POI SID JSON to a CSV file."
    )
    parser.add_argument(
        "--input_file",
        required=True,
        help="Path to tokens.json containing item2tokens.",
    )
    parser.add_argument(
        "--output_file",
        required=True,
        help="Path to the output POI SID CSV.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input_file)
    output_path = Path(args.output_file)

    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    item2tokens = data.get("item2tokens")
    if not isinstance(item2tokens, dict):
        raise ValueError(
            f"{input_path} does not contain a valid 'item2tokens' mapping."
        )

    try:
        sorted_items = sorted(
            item2tokens.items(),
            key=lambda item: int(item[0]),
        )
    except (TypeError, ValueError) as error:
        raise ValueError("All POI IDs must be integer-compatible strings.") from error

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["poi_id", "sid"])
        writer.writerows(sorted_items)

    print(f"Saved {len(sorted_items)} POI SIDs to {output_path}")


if __name__ == "__main__":
    main()
