#!/bin/bash

export CUDA_VISIBLE_DEVICES=1,2,3,4

OUTPUT_DIR="./outputs/.../stage2"
mkdir -p "$OUTPUT_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$OUTPUT_DIR/..._${TIMESTAMP}.log"

STAGE2_EPOCHS=10

nohup torchrun \
    --nproc_per_node 4 \
    --master_port 29168 \
    sft.py \
    --base_model "/path/to/your/stage1/checkpoint-..." \
    --batch_size 1024 \
    --micro_batch_size 2 \
    --train_file "/path/to/your/datasets/.../train.csv" \
    --eval_file "/path/to/your/datasets/.../valid.csv" \
    --output_dir "$OUTPUT_DIR" \
    --user_sid_csv "/path/to/your/rqvae/data/.../user_sid.csv" \
    --poi_sid_csv "/path/to/your/rqvae/data/.../poi_sid.csv" \
    --poi_categories_csv "/path/to/your/datasets/.../POI_category.csv" \
    --user_pref_json "/path/to/your/.../user_preference.json" \
    --user_pref_train_json "/path/to/your/.../user_preference_train.json" \
    --poi_user_counts_csv "/path/to/your/datasets/.../poi_user_counts.csv" \
    --task1_loo_k 0 \
    --task2_loo_k 0 \
    --task3_loo_k 0 \
    --task9_loo_k 0 \
    --train_tasks "4,5,6,7,8,9" \
    --num_epochs "$STAGE2_EPOCHS" \
    --learning_rate 1e-4 \
    --freeze_LLM False \
    --freeze_embedding False \
    --cutoff_len 2150 \
    --wandb_project "..." \
    --wandb_run_name "..._${TIMESTAMP}" \
    > "$LOG_FILE" 2>&1 &

echo "Stage 2 training started in the background. Log file: $LOG_FILE"