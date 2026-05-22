#!/bin/bash
# 消融实验重跑脚本（修复 PatchEmbedding+RevIN 对齐后）
# 覆盖 ETTh1 / ETTh2 / ETTm1 / ETTm2，每个数据集 pred_len=96/192/336/720

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -d "venv39" ]; then
    source venv39/bin/activate
fi

LOG="$ROOT/logs_ablation_rerun.txt"
> "$LOG"   # 清空旧日志

run_ablation() {
    local dataset=$1 root=$2 datafile=$3 freq=$4 enc_in=${5:-7}

    echo "" | tee -a "$LOG"
    echo "==========================================" | tee -a "$LOG"
    echo " 数据集: $dataset  $(date '+%H:%M:%S')" | tee -a "$LOG"
    echo "==========================================" | tee -a "$LOG"

    for pred_len in 96 192 336 720; do
        echo "  >>> pred_len = $pred_len" | tee -a "$LOG"
        python exp/exp_ablation.py \
            --data          $dataset \
            --root_path     $root \
            --data_path     $datafile \
            --features      M \
            --target        OT \
            --freq          $freq \
            --seq_len       336 \
            --label_len     96 \
            --pred_len      $pred_len \
            --enc_in        $enc_in \
            --dec_in        $enc_in \
            --c_out         $enc_in \
            --d_model       256 \
            --n_heads       8 \
            --e_layers      2 \
            --d_ff          512 \
            --factor        5 \
            --embed         timeF \
            --dropout       0.2 \
            --train_epochs  30 \
            --batch_size    32 \
            --patience      5 \
            --learning_rate 1e-4 \
            --weight_decay  1e-4 \
            --lradj         cosine \
            --noise_std     0.01 \
            --mask_ratio    0.05 \
            --result_dir    ./results/ablation \
            --num_workers   0 \
            --use_gpu 2>&1 | tee -a "$LOG"
    done
}

START=$(date +%s)
echo "消融实验重跑开始: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG"

run_ablation ETTh1   ./data/ETT  ETTh1.csv   h  7
run_ablation ETTh2   ./data/ETT  ETTh2.csv   h  7
run_ablation ETTm1   ./data/ETT  ETTm1.csv   t  7
run_ablation ETTm2   ./data/ETT  ETTm2.csv   t  7

# Weather 单独处理（21个变量）
echo "" | tee -a "$LOG"
echo "==========================================" | tee -a "$LOG"
echo " 数据集: Weather  $(date '+%H:%M:%S')" | tee -a "$LOG"
echo "==========================================" | tee -a "$LOG"
for pred_len in 96 192 336 720; do
    echo "  >>> pred_len = $pred_len" | tee -a "$LOG"
    python exp/exp_ablation.py \
        --data          Weather \
        --root_path     ./data \
        --data_path     weather.csv \
        --features      M \
        --target        OT \
        --freq          h \
        --seq_len       336 \
        --label_len     96 \
        --pred_len      $pred_len \
        --enc_in        21 \
        --dec_in        21 \
        --c_out         21 \
        --d_model       256 \
        --n_heads       8 \
        --e_layers      2 \
        --d_ff          512 \
        --factor        5 \
        --embed         timeF \
        --dropout       0.2 \
        --train_epochs  30 \
        --batch_size    32 \
        --patience      5 \
        --learning_rate 1e-4 \
        --weight_decay  1e-4 \
        --lradj         cosine \
        --noise_std     0.01 \
        --mask_ratio    0.05 \
        --result_dir    ./results/ablation \
        --num_workers   0 \
        --use_gpu 2>&1 | tee -a "$LOG"
done

ELAPSED=$(( $(date +%s) - START ))
echo "" | tee -a "$LOG"
echo "全部完成: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG"
echo "总耗时: $((ELAPSED/3600))h$(( (ELAPSED%3600)/60 ))m$((ELAPSED%60))s" | tee -a "$LOG"
echo "结果目录: results/ablation/" | tee -a "$LOG"
