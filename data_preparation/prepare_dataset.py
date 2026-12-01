import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Rebuild one dataset with the experimental preprocessing rules.")
    parser.add_argument("--dataset", required=True, choices=("NYC", "TKY", "CA"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    source = args.data_root / "source" / args.dataset
    destination = args.output_dir or args.data_root / "prepared" / args.dataset
    sample = source / "sample.csv"
    required = [sample]
    if args.dataset in ("NYC", "TKY"):
        required.append(source / "poi_category_mapping.csv")
    raw = args.data_root / "raw/TKY/dataset_TSMC2014_TKY.txt"
    if args.dataset == "TKY":
        required.extend([source / "poi_id_mapping.csv", raw])
    for path in required:
        if not path.is_file():
            parser.error(f"Missing input: {path}. Extract the dataset's source archive and, for TKY, its raw archive.")
    metadata = [
        sys.executable, str(scripts / "build_metadata.py"),
        "--dataset", args.dataset, "--sample", str(sample),
        "--output-dir", str(destination),
        "--audit", str(args.data_root / "audit" / f"{args.dataset}_category_mapping.csv"),
    ]
    if args.dataset == "TKY":
        metadata.extend(["--raw", str(raw)])
    if args.reference:
        metadata.extend(["--verify-dir", str(args.reference)])
    subprocess.run(metadata, check=True)
    sequences = [
        sys.executable, str(scripts / "build_sequences.py"),
        "--sample", str(sample),
        "--categories", str(destination / "POI_category.csv"),
        "--dates", str(destination / "day_of_week_mapping.csv"),
        "--output-dir", str(destination), "--poi-user-counts",
    ]
    row_order = source / "row_order.csv"
    if row_order.is_file():
        sequences.extend(["--row-order", str(row_order)])
    subprocess.run(sequences, check=True)
    verify = [sys.executable, str(scripts / "verify_data.py"), "--data-dir", str(destination)]
    if args.reference:
        verify.extend(["--reference", str(args.reference)])
    subprocess.run(verify, check=True)


if __name__ == "__main__":
    main()
