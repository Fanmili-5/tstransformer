@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
setlocal EnableDelayedExpansion
title TSTransformer Ablation

echo ============================================
echo  TSTransformer Ablation Study
echo  ETTh1 / ETTh2 / ETTm1 / ETTm2 / Weather
echo ============================================

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please activate your environment first.
    pause
    exit /b 1
)

python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('PyTorch:', torch.__version__)"

if not exist logs mkdir logs
if not exist results\ablation mkdir results\ablation
if not exist checkpoints mkdir checkpoints

set LOG=logs\ablation_log.txt
echo Start: %DATE% %TIME% > %LOG%

echo [ETTh1] starting...
for %%P in (96 192 336 720) do (
    echo   ETTh1 pred_len=%%P
    python exp\exp_ablation.py ^
        --data ETTh1 --root_path data\ETT\ --data_path ETTh1.csv ^
        --features M --target OT --freq h ^
        --seq_len 336 --label_len 96 --pred_len %%P ^
        --enc_in 7 --dec_in 7 --c_out 7 ^
        --d_model 256 --n_heads 8 --e_layers 2 --d_ff 512 ^
        --factor 5 --embed timeF --dropout 0.2 ^
        --train_epochs 30 --batch_size 64 --patience 5 ^
        --learning_rate 1e-4 --weight_decay 1e-4 --lradj cosine ^
        --noise_std 0.01 --mask_ratio 0.05 ^
        --result_dir results\ablation ^
        --num_workers 4 --use_gpu >> %LOG% 2>&1
    echo   done ETTh1 pl=%%P
)

echo [ETTh2] starting...
for %%P in (96 192 336 720) do (
    echo   ETTh2 pred_len=%%P
    python exp\exp_ablation.py ^
        --data ETTh2 --root_path data\ETT\ --data_path ETTh2.csv ^
        --features M --target OT --freq h ^
        --seq_len 336 --label_len 96 --pred_len %%P ^
        --enc_in 7 --dec_in 7 --c_out 7 ^
        --d_model 256 --n_heads 8 --e_layers 2 --d_ff 512 ^
        --factor 5 --embed timeF --dropout 0.2 ^
        --train_epochs 30 --batch_size 64 --patience 5 ^
        --learning_rate 1e-4 --weight_decay 1e-4 --lradj cosine ^
        --noise_std 0.01 --mask_ratio 0.05 ^
        --result_dir results\ablation ^
        --num_workers 4 --use_gpu >> %LOG% 2>&1
    echo   done ETTh2 pl=%%P
)

echo [ETTm1] starting...
for %%P in (96 192 336 720) do (
    echo   ETTm1 pred_len=%%P
    python exp\exp_ablation.py ^
        --data ETTm1 --root_path data\ETT\ --data_path ETTm1.csv ^
        --features M --target OT --freq t ^
        --seq_len 336 --label_len 96 --pred_len %%P ^
        --enc_in 7 --dec_in 7 --c_out 7 ^
        --d_model 256 --n_heads 8 --e_layers 2 --d_ff 512 ^
        --factor 5 --embed timeF --dropout 0.2 ^
        --train_epochs 30 --batch_size 64 --patience 5 ^
        --learning_rate 1e-4 --weight_decay 1e-4 --lradj cosine ^
        --noise_std 0.01 --mask_ratio 0.05 ^
        --result_dir results\ablation ^
        --num_workers 4 --use_gpu >> %LOG% 2>&1
    echo   done ETTm1 pl=%%P
)

echo [ETTm2] starting...
for %%P in (96 192 336 720) do (
    echo   ETTm2 pred_len=%%P
    python exp\exp_ablation.py ^
        --data ETTm2 --root_path data\ETT\ --data_path ETTm2.csv ^
        --features M --target OT --freq t ^
        --seq_len 336 --label_len 96 --pred_len %%P ^
        --enc_in 7 --dec_in 7 --c_out 7 ^
        --d_model 256 --n_heads 8 --e_layers 2 --d_ff 512 ^
        --factor 5 --embed timeF --dropout 0.2 ^
        --train_epochs 30 --batch_size 64 --patience 5 ^
        --learning_rate 1e-4 --weight_decay 1e-4 --lradj cosine ^
        --noise_std 0.01 --mask_ratio 0.05 ^
        --result_dir results\ablation ^
        --num_workers 4 --use_gpu >> %LOG% 2>&1
    echo   done ETTm2 pl=%%P
)

echo [Weather] starting...
for %%P in (96 192 336 720) do (
    echo   Weather pred_len=%%P
    python exp\exp_ablation.py ^
        --data Weather --root_path data\ --data_path weather.csv ^
        --features M --target OT --freq h ^
        --seq_len 336 --label_len 96 --pred_len %%P ^
        --enc_in 21 --dec_in 21 --c_out 21 ^
        --d_model 256 --n_heads 8 --e_layers 2 --d_ff 512 ^
        --factor 5 --embed timeF --dropout 0.2 ^
        --train_epochs 30 --batch_size 64 --patience 5 ^
        --learning_rate 1e-4 --weight_decay 1e-4 --lradj cosine ^
        --noise_std 0.01 --mask_ratio 0.05 ^
        --result_dir results\ablation ^
        --num_workers 4 --use_gpu >> %LOG% 2>&1
    echo   done Weather pl=%%P
)

echo ============================================
echo  All done! Results in results\ablation\
echo  Log: %LOG%
echo ============================================
pause
