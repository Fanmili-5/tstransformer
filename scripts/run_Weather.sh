#!/bin/bash
# Weather数据集实验脚本（需先将weather.csv放到data/目录）

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

for pred_len in 96 192 336 720; do
  echo "Running pred_len=$pred_len on Weather..."
  /Users/fanmili/transformer_biyesheji/venv39/bin/python train.py \
    --root_path ./data/ \
    --data_path weather.csv \
    --features M \
    --seq_len 336 \
    --label_len 96 \
    --pred_len $pred_len \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --d_model 256 \
    --n_heads 8 \
    --e_layers 2 \
    --d_ff 512 \
    --factor 5 \
    --dropout 0.15 \
    --train_epochs 30 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --lradj cosine \
    --noise_std 0.01 \
    --mask_ratio 0.05 \
    --use_gpu
done
