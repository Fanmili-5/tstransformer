#!/bin/bash
# 全数据集消融实验：ETTh1/ETTh2/ETTm1/ETTm2/Weather
# ETTh1已有结果，本脚本补跑其余4个数据集

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -d "venv39" ]; then
    source venv39/bin/activate
fi

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
RUNDATE=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="$LOG_DIR/ablation_all_${RUNDATE}.log"

log() { echo "$@" | tee -a "$MAIN_LOG"; }

run_ablation() {
    local dataset=$1 root=$2 datafile=$3 freq=$4 enc_in=$5
    log ""
    log "=========================================="
    log " 消融实验  数据集: $dataset  $(date '+%H:%M:%S')"
    log "=========================================="
    local t0=$(date +%s)

    for pred_len in 96 192 336 720; do
        log "  >>> pred_len = $pred_len"
        python exp/exp_ablation.py \
            --data        $dataset \
            --root_path   $root \
            --data_path   $datafile \
            --features    M \
            --target      OT \
            --freq        $freq \
            --seq_len     336 \
            --label_len   96 \
            --pred_len    $pred_len \
            --enc_in      $enc_in \
            --dec_in      $enc_in \
            --c_out       $enc_in \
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
            --use_gpu 2>&1 | tee "$LOG_DIR/ablation_${dataset}_pl${pred_len}.log"
    done

    local elapsed=$(( $(date +%s) - t0 ))
    log "  完成 $dataset  耗时: $((elapsed/60))m$((elapsed%60))s"
}

START_ALL=$(date +%s)
log "消融实验全部数据集启动: $(date '+%Y-%m-%d %H:%M:%S')"

# ETTh1 已有结果，跳过
# run_ablation ETTh1 ./data/ETT ETTh1.csv h 7

run_ablation ETTh2    ./data/ETT  ETTh2.csv   h  7
run_ablation ETTm1    ./data/ETT  ETTm1.csv   t  7
run_ablation ETTm2    ./data/ETT  ETTm2.csv   t  7
run_ablation Weather  ./data      weather.csv  h  21

TOTAL=$(( $(date +%s) - START_ALL ))
log ""
log "全部完成: $(date '+%Y-%m-%d %H:%M:%S')"
log "总耗时: $((TOTAL/3600))h$(( (TOTAL%3600)/60 ))m$((TOTAL%60))s"
log "结果目录: results/ablation/"
log "汇总日志: $MAIN_LOG"
