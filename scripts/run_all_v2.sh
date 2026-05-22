#!/bin/bash
# TSTransformerV2 全数据集训练
# 架构: RevIN + Patch Embedding (多通道，无 CI)
# 优化: batch_size=256, num_workers=4, fp16 autocast
# 预计总耗时: ~10.5h (全部5个)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="$ROOT/venv39/bin/python"

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

RUNDATE=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="$LOG_DIR/run_all_v2_${RUNDATE}.log"

log() { echo "$@" | tee -a "$MAIN_LOG"; }

START_ALL=$(date +%s)
log "============================================"
log " TSTransformerV2 训练开始: $(date '+%Y-%m-%d %H:%M:%S')"
log "============================================"

run() {
    local dataset=$1 root=$2 datafile=$3 freq=$4 enc_in=$5 \
          seq_len=$6 epochs=$7 dropout=$8 bs=$9
    for pred_len in 96 192 336 720; do
        local tag="${dataset}_sl${seq_len}_pl${pred_len}"
        local logf="$LOG_DIR/TSTransformerV2_${tag}.log"
        log ""
        log ">>> $tag  bs=$bs  epochs=$epochs  $(date '+%H:%M:%S')"
        local t0=$(date +%s)

        $PYTHON train.py \
            --model_id      TSTransformerV2 \
            --root_path     "$root" \
            --data_path     "$datafile" \
            --features      M \
            --freq          $freq \
            --seq_len       $seq_len \
            --label_len     48 \
            --pred_len      $pred_len \
            --enc_in        $enc_in \
            --dec_in        $enc_in \
            --c_out         $enc_in \
            --d_model       256 \
            --n_heads       8 \
            --e_layers      2 \
            --d_ff          512 \
            --factor        5 \
            --dropout       $dropout \
            --train_epochs  $epochs \
            --batch_size    $bs \
            --num_workers   4 \
            --patience      5 \
            --learning_rate 1e-4 \
            --lradj         cosine \
            --noise_std     0.01 \
            --mask_ratio    0.05 \
            --use_gpu 2>&1 | tee "$logf"

        local elapsed=$(( $(date +%s) - t0 ))
        log "    完成 $tag  耗时: $((elapsed/60))m$((elapsed%60))s"
    done
}

# ETTh 系列 (hourly, 7 vars, seq_len=96, ~0.8h each)
run ETTh1   "./data/ETT/"  ETTh1.csv  h  7  96  30 0.2  256
run ETTh2   "./data/ETT/"  ETTh2.csv  h  7  96  30 0.2  256

# Weather (hourly, 21 vars, seq_len=336, ~2.7h)
run Weather "./data/"      weather.csv h  21 336 30 0.15 256

# ETTm 系列 (15min, 7 vars, seq_len=96, ~3.1h each)
run ETTm1   "./data/ETT/"  ETTm1.csv  t  7  96  20 0.15 256
run ETTm2   "./data/ETT/"  ETTm2.csv  t  7  96  20 0.15 256

TOTAL=$(( $(date +%s) - START_ALL ))
log ""
log "============================================"
log " 全部完成: $(date '+%Y-%m-%d %H:%M:%S')"
log " 总耗时: $((TOTAL/3600))h$(( (TOTAL%3600)/60 ))m$((TOTAL%60))s"
log " 结果目录: results/TSTransformerV2_*"
log " 汇总日志: $MAIN_LOG"
log " 单项日志: $LOG_DIR/TSTransformerV2_*.log"
log "============================================"
