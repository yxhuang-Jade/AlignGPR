import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Resolve duplicate three-level POI or user SIDs by replacing the "
            "last-level code with a globally unused code selected using "
            "embedding similarity."
        )
    )
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--embedding_path", required=True)
    parser.add_argument(
        "--entity_type",
        choices=("poi", "user"),
        required=True,
        help="POI SIDs use lowercase prefixes; user SIDs use uppercase prefixes.",
    )
    parser.add_argument(
        "--id_column",
        default=None,
        help="Defaults to poi_id for POIs and user_id for users.",
    )
    parser.add_argument("--sid_column", default="sid")
    parser.add_argument(
        "--drop_id_zero",
        action="store_true",
        help="Remove entity ID 0 before collision resolution.",
    )
    parser.add_argument(
        "--embedding_index_offset",
        type=int,
        default=0,
        help=(
            "Embedding row = entity ID + offset. Use 0 when IDs directly index "
            "the embedding matrix, 1 when CSV ID 0 corresponds to embedding row 1, "
            "or -1 when one-based IDs map to zero-based rows."
        ),
    )
    parser.add_argument(
        "--codebook_size",
        type=int,
        default=None,
        help=(
            "Number of valid last-level codes. By default, it is inferred as "
            "max observed code + 1."
        ),
    )
    return parser.parse_args()


def token_prefixes(entity_type):
    return ("a", "b", "c") if entity_type == "poi" else ("A", "B", "C")


def build_sid_pattern(prefixes):
    escaped = [re.escape(prefix) for prefix in prefixes]
    return re.compile(
        rf"^<{escaped[0]}_(\d+)><{escaped[1]}_(\d+)><{escaped[2]}_(\d+)>$"
    )


def parse_sid(sid, pattern):
    match = pattern.fullmatch(str(sid).strip())
    if match is None:
        raise ValueError(f"Invalid three-level SID: {sid}")
    return tuple(int(value) for value in match.groups())


def format_sid(codes, prefixes):
    return "".join(
        f"<{prefix}_{code}>"
        for prefix, code in zip(prefixes, codes)
    )


def main():
    args = parse_args()
    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)
    embedding_path = Path(args.embedding_path)

    id_column = args.id_column
    if id_column is None:
        id_column = "poi_id" if args.entity_type == "poi" else "user_id"

    frame = pd.read_csv(input_path)
    required_columns = {id_column, args.sid_column}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    frame[id_column] = pd.to_numeric(
        frame[id_column],
        errors="raise",
    ).astype(int)

    if frame[id_column].duplicated().any():
        duplicates = frame.loc[
            frame[id_column].duplicated(),
            id_column,
        ].tolist()
        raise ValueError(f"Duplicate entity IDs found: {duplicates[:10]}")

    original_count = len(frame)
    if args.drop_id_zero:
        frame = frame.loc[frame[id_column] != 0].copy()

    frame = frame.sort_values(id_column).reset_index(drop=True)
    print(
        f"Loaded {original_count} rows; retained {len(frame)} rows "
        f"after ID filtering."
    )

    if frame.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
        print(f"Saved an empty CSV to {output_path}")
        return

    prefixes = token_prefixes(args.entity_type)
    pattern = build_sid_pattern(prefixes)

    entity_ids = frame[id_column].to_numpy(dtype=np.int64)
    sid_by_id = dict(
        zip(
            entity_ids.tolist(),
            frame[args.sid_column].astype(str).tolist(),
        )
    )
    codes_by_id = {
        entity_id: parse_sid(sid, pattern)
        for entity_id, sid in sid_by_id.items()
    }

    sid_to_ids = defaultdict(list)
    for entity_id, sid in sid_by_id.items():
        sid_to_ids[sid].append(entity_id)

    collision_groups = [
        sorted(ids)
        for ids in sid_to_ids.values()
        if len(ids) > 1
    ]

    if not collision_groups:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
        print(f"No SID collisions found. Saved {output_path}")
        return

    collision_count = sum(len(group) - 1 for group in collision_groups)
    print(
        f"Found {len(collision_groups)} collision groups affecting "
        f"{collision_count} duplicate assignments."
    )

    embeddings = np.load(embedding_path)
    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional embedding matrix, got {embeddings.shape}."
        )

    embedding_rows = entity_ids + args.embedding_index_offset
    if embedding_rows.min() < 0 or embedding_rows.max() >= embeddings.shape[0]:
        raise ValueError(
            "Entity IDs and embedding rows are misaligned. "
            f"Requested row range [{embedding_rows.min()}, "
            f"{embedding_rows.max()}] for a matrix with "
            f"{embeddings.shape[0]} rows."
        )

    selected_embeddings = embeddings[embedding_rows].astype(
        np.float32,
        copy=False,
    )
    norms = np.linalg.norm(
        selected_embeddings,
        axis=1,
        keepdims=True,
    )
    normalized_embeddings = selected_embeddings / np.maximum(norms, 1e-12)

    id_to_position = {
        entity_id: position
        for position, entity_id in enumerate(entity_ids.tolist())
    }

    observed_last_codes = {
        codes[2]
        for codes in codes_by_id.values()
    }
    codebook_size = args.codebook_size
    if codebook_size is None:
        codebook_size = max(observed_last_codes) + 1
    if codebook_size <= 0:
        raise ValueError("codebook_size must be positive.")

    global_used_sids = {
        sid
        for sid, ids in sid_to_ids.items()
        if len(ids) == 1
    }
    for group in collision_groups:
        global_used_sids.add(sid_by_id[group[0]])

    new_sid_by_id = dict(sid_by_id)
    changed = 0

    for group_index, group in enumerate(collision_groups, start=1):
        keep_id = group[0]
        group_used_last_codes = {codes_by_id[keep_id][2]}
        print(
            f"Resolving group {group_index}/{len(collision_groups)}: "
            f"keeping entity {keep_id} unchanged."
        )

        for entity_id in group[1:]:
            position = id_to_position[entity_id]
            similarities = normalized_embeddings @ normalized_embeddings[position]
            similarities[position] = -np.inf
            ranked_positions = np.argsort(similarities)[::-1]

            first_code, second_code, _ = codes_by_id[entity_id]
            chosen_last_code = None
            source_id = None

            for candidate_position in ranked_positions:
                candidate_id = int(entity_ids[candidate_position])
                candidate_last_code = codes_by_id[candidate_id][2]
                if candidate_last_code in group_used_last_codes:
                    continue

                candidate_sid = format_sid(
                    (first_code, second_code, candidate_last_code),
                    prefixes,
                )
                if candidate_sid not in global_used_sids:
                    chosen_last_code = candidate_last_code
                    source_id = candidate_id
                    break

            if chosen_last_code is None:
                for candidate_last_code in range(codebook_size):
                    if candidate_last_code in group_used_last_codes:
                        continue

                    candidate_sid = format_sid(
                        (first_code, second_code, candidate_last_code),
                        prefixes,
                    )
                    if candidate_sid not in global_used_sids:
                        chosen_last_code = candidate_last_code
                        break

            if chosen_last_code is None:
                raise RuntimeError(
                    f"No globally unique SID is available for entity {entity_id}. "
                    "Increase the last-level codebook size."
                )

            new_sid = format_sid(
                (first_code, second_code, chosen_last_code),
                prefixes,
            )
            old_sid = new_sid_by_id[entity_id]
            new_sid_by_id[entity_id] = new_sid
            global_used_sids.add(new_sid)
            group_used_last_codes.add(chosen_last_code)
            changed += 1

            if source_id is None:
                source_description = "the first globally unused last-level code"
            else:
                source_description = f"the nearest entity {source_id}"

            print(
                f"  {entity_id}: {old_sid} -> {new_sid} "
                f"using {source_description}"
            )

    frame[args.sid_column] = frame[id_column].map(new_sid_by_id)

    if frame[args.sid_column].duplicated().any():
        duplicate_sids = frame.loc[
            frame[args.sid_column].duplicated(keep=False),
            args.sid_column,
        ].unique()
        raise RuntimeError(
            "Collision resolution did not produce globally unique SIDs: "
            f"{duplicate_sids[:10].tolist()}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    print(
        f"Resolved {changed} duplicate assignments and saved globally unique "
        f"SIDs to {output_path}"
    )


if __name__ == "__main__":
    main()
