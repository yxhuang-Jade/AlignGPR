import pandas as pd
import sys


def generate_info_file(poi_sid_csv, output_info_file):
    df = pd.read_csv(poi_sid_csv)
    sids = df["sid"].tolist()

    with open(output_info_file, "w") as f:
        for sid in sids:
            f.write(f"{sid}\tplaceholder\tplaceholder\n")

    print(
        f"Info file generated with {len(sids)} entries at "
        f"{output_info_file}"
    )


if __name__ == "__main__":
    poi_sid_csv = "/path/to/your/poi_sid.csv"
    output_info_file = "./info_file.txt"
    generate_info_file(poi_sid_csv, output_info_file)