#!/bin/bash
# ECL（Electricity Consuming Load）数据集实验脚本
# 数据文件：data/electricity.csv（321变量，小时级）
# 下载：https://github.com/zhouhaoyi/Informer2020 → dataset → electricity.csv

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="$ROOT/venv39/bin/python"

for pred_len in 96 192 336 720; do
  echo "Running pred_len=$pred_len on ECL..."
  $PYTHON train.py \
    --root_path ./data/ \
    --data_path electricity.csv \
    --features M \
    --freq h \
    --seq_len 336 \
    --label_len 96 \
    --pred_len $pred_len \
    --enc_in 321 --dec_in 321 --c_out 321 \
    --d_model 256 --n_heads 8 --e_layers 2 --d_ff 512 \
    --factor 5 --dropout 0.15 \
    --train_epochs 30 \
    --batch_size 16 \
    --learning_rate 1e-4 \
    --lradj cosine \
    --noise_std 0.01 --mask_ratio 0.05 \
    --use_gpu
done
