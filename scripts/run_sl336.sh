#!/bin/bash
# TSTransformerV2 sl336 补跑 — ETTh1 + ETTm1
# 目的：验证更长lookback对patch模块的提升效果

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="$ROOT/venv39/bin/python"

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

RUNDATE=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="$LOG_DIR/run_sl336_${RUNDATE}.log"

log() { echo "$@" | tee -a "$MAIN_LOG"; }

START_ALL=$(date +%s)
log "============================================"
log " TSTransformerV2 sl336补跑: $(date '+%Y-%m-%d %H:%M:%S')"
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

# ETTh1 sl336 (hourly, 7 vars)
run ETTh1 "./data/ETT/" ETTh1.csv h 7 336 30 0.2 256

# ETTm1 sl336 (15min, 7 vars)
run ETTm1 "./data/ETT/" ETTm1.csv t 7 336 20 0.15 256

TOTAL=$(( $(date +%s) - START_ALL ))
log ""
log "============================================"
log " 全部完成: $(date '+%Y-%m-%d %H:%M:%S')"
log " 总耗时: $((TOTAL/3600))h$(( (TOTAL%3600)/60 ))m$((TOTAL%60))s"
log " 结果目录: results/TSTransformerV2_*sl336*"
log " 汇总日志: $MAIN_LOG"
log "============================================"
