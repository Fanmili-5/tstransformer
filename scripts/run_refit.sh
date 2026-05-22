#!/bin/bash
# 方案B：对过拟合数据集使用轻量配置重跑
# 目标：ETTh1, ETTm1, Weather
# 策略：d_model=128, n_heads=4, d_ff=256，dropout=0.35，weight_decay=1e-3
# ETTh2/ETTm2 已SOTA不动

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source venv39/bin/activate 2>/dev/null || true

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
RUNDATE=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="$LOG_DIR/run_refit_${RUNDATE}.log"

log() { echo "$@" | tee -a "$MAIN_LOG"; }

run() {
    local dataset=$1 root=$2 datafile=$3 freq=$4 enc_in=$5 \
          seq_len=$6 epochs=$7 bs=$8
    for pred_len in 96 192 336 720; do
        local tag="${dataset}_sl${seq_len}_pl${pred_len}"
        local logf="$LOG_DIR/refit_${tag}.log"
        log ""
        log ">>> $tag  $(date '+%H:%M:%S')"
        local t0=$(date +%s)

        venv39/bin/python train.py \
            --model_id      TSTransformerV2_refit \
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
            --d_model       128 \
            --n_heads       4 \
            --e_layers      3 \
            --d_ff          256 \
            --factor        5 \
            --dropout       0.35 \
            --train_epochs  $epochs \
            --batch_size    $bs \
            --num_workers   4 \
            --patience      7 \
            --learning_rate 5e-4 \
            --weight_decay  1e-3 \
            --lradj         cosine \
            --noise_std     0.01 \
            --mask_ratio    0.05 \
            --use_gpu 2>&1 | tee "$logf"

        local elapsed=$(( $(date +%s) - t0 ))
        log "    完成 $tag  耗时: $((elapsed/60))m$((elapsed%60))s"
    done
}

START_ALL=$(date +%s)
log "========================================"
log " 方案B 重训练开始: $(date '+%Y-%m-%d %H:%M:%S')"
log " 配置: d_model=128 n_heads=4 d_ff=256"
log "       dropout=0.35 weight_decay=1e-3"
log "========================================"

# ETTh1: hourly, 7 vars, seq_len=336
run ETTh1   ./data/ETT  ETTh1.csv   h  7  336  50  32

# ETTm1: 15min, 7 vars, seq_len=336
run ETTm1   ./data/ETT  ETTm1.csv   t  7  336  40  32

# Weather: hourly, 21 vars, seq_len=336
run Weather ./data      weather.csv  h  21 336  40  32

TOTAL=$(( $(date +%s) - START_ALL ))
log ""
log "========================================"
log " 全部完成: $(date '+%Y-%m-%d %H:%M:%S')"
log " 总耗时: $((TOTAL/3600))h$(( (TOTAL%3600)/60 ))m$((TOTAL%60))s"
log " 结果目录: results/TSTransformerV2_refit_*"
log "========================================"
