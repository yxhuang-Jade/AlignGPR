#!/bin/bash

MODEL_PATH="/path/to/your/trained/model/checkpoint-xxx"
EXP_NAME="xxx"
CATEGORY="your dataset name"

TEST_CSV="/path/to/your/datasets/.../test.csv"
USER_SID_CSV="/path/to/your/rqvae/data/datasets/user_sid.csv"
POI_SID_CSV="/path/to/your/rqvae/data/datasets/poi_sid.csv"
POI_CATEGORIES_CSV="/path/to/your/datasets/datasets/new_hi/new_50/POI_category.csv"
USER_PREF_JSON="/path/to/your/user_preferences/datasets/user_preference_user.json"
USER_PREF_TRAIN_JSON="/path/to/your/user_preferences/datasets/user_preference_train.json"
POI_USER_COUNTS_CSV="/path/to/your/datasets/.../poi_user_counts.csv"

GPU_LIST="1,2,3,4"
GPU_ARRAY=(1 2 3 4)

BATCH_SIZE=4
NUM_BEAMS=20
MAX_NEW_TOKENS=64
LENGTH_PENALTY=0.0
MAX_LEN=2150 
SEED=42

TEMP_INFO="./temp_info_${CATEGORY}.txt"
awk -F',' 'NR>1 {print $2}' "$POI_SID_CSV" > "$TEMP_INFO"

OUTPUT_BASE="./results/${EXP_NAME}"
mkdir -p "$OUTPUT_BASE"

TEMP_DIR="./temp/${EXP_NAME}"
rm -rf "$TEMP_DIR"
mkdir -p "$TEMP_DIR"

echo "=== Step 1: Splitting test data ==="
CUDA_VISIBLE_DEVICES="" python split.py \
    --input_path "$TEST_CSV" \
    --output_path "$TEMP_DIR" \
    --cuda_list "$GPU_LIST"

split_exit=$?
if [ "$split_exit" -ne 0 ]; then
    echo "ERROR: split.py failed with exit code $split_exit"
    exit 1
fi

FIRST_GPU="${GPU_ARRAY[0]}"
if [ ! -f "$TEMP_DIR/${FIRST_GPU}.csv" ]; then
    echo "ERROR: No split files generated (expected ${FIRST_GPU}.csv)"
    exit 1
fi

echo "Split completed:"
find "$TEMP_DIR" -maxdepth 1 -type f -name "*.csv" -print

echo "=== Step 2: Parallel evaluation ==="
for gpu in "${GPU_ARRAY[@]}"; do
    if [ -f "$TEMP_DIR/${gpu}.csv" ]; then
        echo "Launching GPU $gpu"
        CUDA_VISIBLE_DEVICES="$gpu" python evaluate.py \
            --base_model "$MODEL_PATH" \
            --test_data_path "$TEMP_DIR/${gpu}.csv" \
            --user_sid_csv "$USER_SID_CSV" \
            --poi_sid_csv "$POI_SID_CSV" \
            --info_file "$TEMP_INFO" \
            --result_json_data "$TEMP_DIR/${gpu}.json" \
            --batch_size "$BATCH_SIZE" \
            --num_beams "$NUM_BEAMS" \
            --max_new_tokens "$MAX_NEW_TOKENS" \
            --length_penalty "$LENGTH_PENALTY" \
            --max_len "$MAX_LEN" \
            --seed "$SEED" &
    else
        echo "WARNING: $TEMP_DIR/${gpu}.csv is missing; skipping GPU $gpu"
    fi
done

wait

shopt -s nullglob
JSON_FILES=("$TEMP_DIR"/*.json)
shopt -u nullglob

if [ "${#JSON_FILES[@]}" -eq 0 ]; then
    echo "ERROR: No JSON files generated in $TEMP_DIR"
    exit 1
fi

echo "Evaluation completed. JSON files:"
printf '%s\n' "${JSON_FILES[@]}"

echo "=== Step 3: Merging results ==="
cuda_list=$(printf '%s\n' "${JSON_FILES[@]}" \
    | sed 's#.*/##' \
    | sed 's/\.json$//' \
    | paste -sd, -)

FINAL_JSON="$OUTPUT_BASE/final_result.json"

python merge.py \
    --input_path "$TEMP_DIR" \
    --output_path "$FINAL_JSON" \
    --cuda_list "$cuda_list"

merge_exit=$?
if [ "$merge_exit" -ne 0 ]; then
    echo "ERROR: merge.py failed with exit code $merge_exit"
    exit 1
fi

if [ ! -s "$FINAL_JSON" ]; then
    echo "ERROR: Merged JSON file is empty: $FINAL_JSON"
    exit 1
fi

echo "Merged JSON file size: $(du -h "$FINAL_JSON" | cut -f1)"
echo "First few lines of merged JSON:"
head -n 3 "$FINAL_JSON"

echo "=== Step 4: Calculating metrics ==="
python calc.py \
    --path "$FINAL_JSON" \
    --poi_sid_csv "$POI_SID_CSV"

calc_exit=$?
if [ "$calc_exit" -ne 0 ]; then
    echo "ERROR: calc.py failed with exit code $calc_exit"
    echo "Please check the content of $FINAL_JSON"
    exit 1
fi

echo "Evaluation completed. Results saved to $FINAL_JSON"