#!/bin/bash
# ETTm1数据集实验脚本（15分钟级，freq=t）
# 预测长度: 96, 192, 336, 720

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

for pred_len in 96 192 336 720; do
  echo "Running pred_len=$pred_len on ETTm1..."
  /Users/fanmili/transformer_biyesheji/venv39/bin/python train.py \
    --root_path ./data/ETT/ \
    --data_path ETTm1.csv \
    --features M \
    --freq t \
    --seq_len 336 \
    --label_len 96 \
    --pred_len $pred_len \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --d_model 256 \
    --n_heads 8 \
    --e_layers 2 \
    --d_ff 512 \
    --factor 5 \
    --dropout 0.15 \
    --train_epochs 20 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --lradj cosine \
    --noise_std 0.01 \
    --mask_ratio 0.05 \
    --use_gpu
done
