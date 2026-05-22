#!/bin/bash
# 消融实验启动脚本
# 在 ETTh1 数据集上跑 4 种预测长度（96/192/336/720）的消融实验
# 结果保存在 results/ablation/ 目录

set -e

# 激活虚拟环境（按需修改路径）
if [ -d "venv39" ]; then
    source venv39/bin/activate
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DATA_ROOT="./data/ETT"
DATA="ETTh1"
DATA_PATH="ETTh1.csv"

# GPU 配置
GPU_FLAG="--use_gpu"

echo "=========================================="
echo " 消融实验  数据集: $DATA"
echo "=========================================="

for PRED_LEN in 96 192 336 720; do
    echo ""
    echo ">>> pred_len = $PRED_LEN"

    python exp/exp_ablation.py \
        --data        $DATA \
        --root_path   $DATA_ROOT \
        --data_path   $DATA_PATH \
        --features    M \
        --target      OT \
        --freq        h \
        --seq_len     336 \
        --label_len   96 \
        --pred_len    $PRED_LEN \
        --enc_in      7 \
        --dec_in      7 \
        --c_out       7 \
        --d_model     256 \
        --n_heads     8 \
        --e_layers    2 \
        --d_ff        512 \
        --factor      5 \
        --embed       timeF \
        --dropout     0.2 \
        --train_epochs 30 \
        --batch_size  32 \
        --patience    5 \
        --learning_rate 1e-4 \
        --weight_decay  1e-4 \
        --lradj       cosine \
        --noise_std   0.01 \
        --mask_ratio  0.05 \
        --result_dir  ./results/ablation \
        --num_workers 0 \
        $GPU_FLAG

done

echo ""
echo "全部消融实验完成，结果在 results/ablation/"
