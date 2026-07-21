#!/bin/bash

DATASET="TKY"
DATA_PATH="/path/to/your/data_embedding/TKY/TKY_user_NewFinal.emb.npy"
CKPT_DIR="/path/to/your/checkpoints/TKY_NewFinal_128user"
CKPT_NAME="TKY_NewFinal_128user"

LR=0.001
EPOCHS=10000
BATCH_SIZE=2048
IN_DIM=2688
E_DIM=64
NUM_EMB_LIST=(128 128 128)
LAYERS=(2048 1024 512 256 128)
VQ_TYPE="ema"

PCA_DIM=0
PCA_WHITEN=True

TRAIN_DEVICE="cuda:0"
TOKEN_DEVICE="cuda:0"
OUTPUT_PATH="/path/to/your/generated_tokens/TKY/TKY_NewFinal_128user/tokens.json"

mkdir -p "$CKPT_DIR"
mkdir -p "$(dirname "$OUTPUT_PATH")"

echo "Starting training..."
echo "Input dimension: ${IN_DIM}"
echo "PCA dimension: ${PCA_DIM}"

python -u main.py \
    --lr "$LR" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --weight_decay 0.0 \
    --lr_scheduler_type constant \
    --dropout_prob 0.0 \
    --bn False \
    --in_dim "$IN_DIM" \
    --e_dim "$E_DIM" \
    --quant_loss_weight 1.0 \
    --beta 0.25 \
    --num_emb_list "${NUM_EMB_LIST[@]}" \
    --sk_epsilons 0.0 0.0 0.03 \
    --layers "${LAYERS[@]}" \
    --vq_type "$VQ_TYPE" \
    --kmeans_init True \
    --kmeans_iters 100 \
    --sk_iters 50 \
    --decay 0.99 \
    --eps 1e-5 \
    --pca_dim "$PCA_DIM" \
    --pca_whiten "$PCA_WHITEN" \
    --device "$TRAIN_DEVICE" \
    --data_path "$DATA_PATH" \
    --ckpt_dir "$CKPT_DIR" \
    --ckpt_name "$CKPT_NAME" \
    --save_limit 5 \
    --eval_step 100 \
    --warmup_epochs 50

train_exit=$?

if [ "$train_exit" -ne 0 ]; then
    echo "Training failed with exit code $train_exit"
    exit "$train_exit"
fi

echo "RQVAE training completed successfully."
