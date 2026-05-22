#!/bin/bash
# 重新测评 ETTh1 四组结果，获取归一化 MSE/MAE

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

for pred_len in 96 192 336 720; do
  echo "Re-evaluating ETTh1 pred_len=$pred_len ..."
  python train.py \
    --is_training 0 \
    --root_path ./data/ETT/ \
    --data_path ETTh1.csv \
    --features M \
    --seq_len 96 \
    --label_len 48 \
    --pred_len $pred_len \
    --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 256 --n_heads 8 --e_layers 2 --d_ff 512 \
    --factor 5 --dropout 0.1 \
    --batch_size 32 \
    --noise_std 0.01 --mask_ratio 0.05 \
    --use_gpu
done
