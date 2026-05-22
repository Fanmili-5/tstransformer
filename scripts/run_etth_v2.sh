#!/bin/bash
# TSTransformerV2 仅跑 ETTh1 + ETTh2
# RevIN + CI + Patch — 约 5.5h 完成

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="$ROOT/venv39/bin/python"

run() {
    local dataset=$1 data_path=$2 freq=$3 enc_in=$4 seq_len=$5 epochs=$6 dropout=$7
    for pred_len in 96 192 336 720; do
        echo ">>> $dataset sl=${seq_len} pl=${pred_len}"
        $PYTHON train.py \
            --model_id    TSTransformerV2 \
            --root_path   "./data/$(dirname $data_path)/" \
            --data_path   "$(basename $data_path)" \
            --features    M \
            --freq        $freq \
            --seq_len     $seq_len \
            --label_len   48 \
            --pred_len    $pred_len \
            --enc_in      $enc_in \
            --dec_in      $enc_in \
            --c_out       $enc_in \
            --d_model     256 \
            --n_heads     8 \
            --e_layers    2 \
            --d_ff        512 \
            --factor      5 \
            --dropout     $dropout \
            --train_epochs $epochs \
            --batch_size  128 \
            --patience    5 \
            --learning_rate 1e-4 \
            --lradj       cosine \
            --noise_std   0.01 \
            --mask_ratio  0.05 \
            --use_gpu
    done
}

echo "=========================================="
echo " TSTransformerV2: ETTh1 + ETTh2"
echo " RevIN + CI + Patch  (~5.5h)"
echo "=========================================="

run ETTh1  ETT/ETTh1.csv  h  7  96  30  0.2
run ETTh2  ETT/ETTh2.csv  h  7  96  30  0.2

echo ""
echo "ETTh 全部完成，结果在 results/TSTransformerV2_ETTh*"
