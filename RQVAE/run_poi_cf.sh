#!/bin/bash

DATASET="TKY"
DATA_PATH="/path/to/your/data_embedding/TKY/TKY_POI.emb.npy"
MODEL_PATH="/path/to/your/checkpoints/.../TKY_best_collision.pth"
OUTPUT_DIR="/path/to/your/generated_tokens/TKY/TKY"
OUTPUT_FILE="tokens.json"
OUTPUT_PATH="${OUTPUT_DIR}/${OUTPUT_FILE}"

BATCH_SIZE=2048
NUM_WORKERS=4
DEVICE="cuda:0"
USE_SK=true
RESOLVE_CONFLICTS=false

mkdir -p "$OUTPUT_DIR"

echo "Starting token generation for dataset: ${DATASET}"
echo "Model path: ${MODEL_PATH}"
echo "Data path: ${DATA_PATH}"
echo "Output path: ${OUTPUT_PATH}"

if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model file does not exist: $MODEL_PATH"
    exit 1
fi

if [ ! -f "$DATA_PATH" ]; then
    echo "Error: Data file does not exist: $DATA_PATH"
    exit 1
fi

python -u generate_poi_cf.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --output_path "$OUTPUT_PATH" \
    --batch_size "$BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --device "$DEVICE" \
    --use_sk "$USE_SK" \
    --resolve_conflicts "$RESOLVE_CONFLICTS"

generation_exit=$?

if [ "$generation_exit" -ne 0 ]; then
    echo "Token generation failed with exit code $generation_exit"
    exit "$generation_exit"
fi

echo "Token generation completed successfully."
echo "Output saved to: $OUTPUT_PATH"