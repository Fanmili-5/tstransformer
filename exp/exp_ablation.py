"""
消融实验入口
顺序训练7个变体，收集MAE/MSE/RMSE/MAPE/SMAPE/R²，输出对比表格并保存CSV。

运行方式：
    python exp/exp_ablation.py --data ETTh1 --data_path ETTh1.csv \
        --seq_len 96 --pred_len 96 --train_epochs 10

7个变体：
    Full        原始TSTransformer（基准）
    wo_LSAM     标准MultiHeadAttention替换LSAM
    wo_ATSD     去掉分解，整体LSAM编码
    wo_MFE      去掉多尺度特征提取
    wo_FEM      去掉小波特征增强
    wo_TPE      去掉时间感知位置编码
    wo_NRTS     去掉噪声鲁棒训练策略（NR-TS）
"""

import os
import sys
import argparse
import csv

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm

# 确保根目录在路径中
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_provider.data_factory import data_provider
from models.TSTransformer import TSTransformer
from models.ablation_variants import (
    TSTransformer_woLSAM,
    TSTransformer_woATSD,
    TSTransformer_woMFE,
    TSTransformer_woFEM,
    TSTransformer_woTPE,
)
from utils.tools import EarlyStopping, adjust_learning_rate, plot_loss_curve
from utils.metrics import metric
from utils.augmentation import NoiseRobustTrainingStrategy


# ---------------------------------------------------------------------------
# 消融实验配置
# ---------------------------------------------------------------------------
VARIANTS = [
    ('Full',    True),    # (变体名, NR-TS是否启用)
    ('wo_LSAM', True),
    ('wo_ATSD', True),
    ('wo_MFE',  True),
    ('wo_FEM',  True),
    ('wo_TPE',  True),
    ('wo_NRTS', False),   # 与Full相同模型，关闭NR-TS
]

MODEL_MAP = {
    'Full':    TSTransformer,
    'wo_LSAM': TSTransformer_woLSAM,
    'wo_ATSD': TSTransformer_woATSD,
    'wo_MFE':  TSTransformer_woMFE,
    'wo_FEM':  TSTransformer_woFEM,
    'wo_TPE':  TSTransformer_woTPE,
    'wo_NRTS': TSTransformer,   # 同Full，仅NR-TS关闭
}

VARIANT_DESC = {
    'Full':    '完整模型（基准）',
    'wo_LSAM': '去掉LSAM（用标准MHA）',
    'wo_ATSD': '去掉ATSD（无序列分解）',
    'wo_MFE':  '去掉MFE（无多尺度提取）',
    'wo_FEM':  '去掉FEM（无小波增强）',
    'wo_TPE':  '去掉TPE（标准正弦位置编码）',
    'wo_NRTS': '去掉NR-TS（无噪声增强训练）',
}


# ---------------------------------------------------------------------------
# 单次训练+测试
# ---------------------------------------------------------------------------
def run_variant(args, variant_name, use_nrts, device):
    """训练一个变体并返回测试指标"""

    print(f'\n{"="*60}')
    print(f'  变体: {variant_name}  |  {VARIANT_DESC[variant_name]}')
    print(f'{"="*60}')

    # 构建模型
    model_cls = MODEL_MAP[variant_name]
    model = model_cls(args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'参数量: {n_params:,}')

    # 数据
    train_data, train_loader = data_provider(args, 'train')
    _, vali_loader  = data_provider(args, 'val')
    test_data, test_loader   = data_provider(args, 'test')

    # NR-TS增强
    augmentor = NoiseRobustTrainingStrategy(
        noise_std=args.noise_std,
        mask_ratio=args.mask_ratio,
        enabled=use_nrts,
    )

    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate,
                           weight_decay=args.weight_decay)
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    ckpt_dir = os.path.join(args.checkpoints, f'ablation_{variant_name}')
    os.makedirs(ckpt_dir, exist_ok=True)

    early_stopping = EarlyStopping(
        patience=args.patience,
        verbose=False,
        save_path=os.path.join(ckpt_dir, 'checkpoint.pth')
    )

    train_losses, val_losses = [], []

    for epoch in range(args.train_epochs):
        model.train()
        augmentor.set_enabled(use_nrts)
        epoch_loss = []

        for batch_x, batch_y, batch_x_mark, batch_y_mark in train_loader:
            optimizer.zero_grad()
            batch_x = augmentor(batch_x.float().to(device))
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)

            outputs, _ = model(batch_x, batch_x_mark)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]

            loss = criterion(outputs, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss.append(loss.item())

        train_loss = np.mean(epoch_loss)
        vali_loss  = _vali(model, vali_loader, criterion, args, device)
        train_losses.append(train_loss)
        val_losses.append(vali_loss)

        print(f'  Epoch {epoch+1:2d}/{args.train_epochs} | '
              f'Train: {train_loss:.4f} | Val: {vali_loss:.4f}')

        early_stopping(vali_loss, model)
        scheduler.step(vali_loss)
        if early_stopping.early_stop:
            print('  Early stopping.')
            break

    # 绘制损失曲线
    plot_loss_curve(
        train_losses, val_losses,
        save_path=os.path.join(ckpt_dir, 'loss_curve.pdf')
    )

    # 加载最优模型
    model.load_state_dict(
        torch.load(os.path.join(ckpt_dir, 'checkpoint.pth'), map_location=device)
    )

    # 测试
    metrics = _test(model, test_data, test_loader, args, device)
    mae, mse, rmse, mape, smape, r2 = metrics
    print(f'  MAE={mae:.4f}  MSE={mse:.4f}  RMSE={rmse:.4f}  '
          f'MAPE={mape:.2f}%  R²={r2:.4f}')

    return metrics, n_params


def _vali(model, loader, criterion, args, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, _ in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            outputs, _ = model(batch_x, batch_x_mark)
            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]
            losses.append(criterion(outputs, batch_y).item())
    return np.mean(losses)


def _test(model, test_data, loader, args, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, _ in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            outputs, _ = model(batch_x, batch_x_mark)
            f_dim = -1 if args.features == 'MS' else 0
            preds.append(outputs[:, -args.pred_len:, f_dim:].cpu().numpy())
            trues.append(batch_y[:, -args.pred_len:, f_dim:].cpu().numpy())

    preds = np.concatenate(preds, 0)   # (N, pred_len, n_out)
    trues = np.concatenate(trues, 0)

    # 逆标准化：scaler期望 (*, n_vars) ，需要补全到完整列数再取目标列
    n_vars = test_data.scaler.scale_.shape[0]
    n_out  = preds.shape[-1]

    def inv(arr):
        B, T, C = arr.shape
        flat = arr.reshape(-1, C)
        if C < n_vars:
            # 补全为n_vars列（补0，仅为了调用inverse_transform）
            buf = np.zeros((flat.shape[0], n_vars), dtype=flat.dtype)
            buf[:, -C:] = flat
            buf = test_data.inverse_transform(buf)
            return buf[:, -C:].reshape(B, T, C)
        return test_data.inverse_transform(flat).reshape(B, T, C)

    preds_inv = inv(preds)
    trues_inv = inv(trues)

    return metric(preds_inv, trues_inv)


# ---------------------------------------------------------------------------
# 打印汇总表格 + 保存CSV
# ---------------------------------------------------------------------------
def print_table(results):
    header = f"{'变体':<12} {'MAE':>8} {'MSE':>8} {'RMSE':>8} {'MAPE%':>8} {'SMAPE%':>8} {'R²':>8} {'参数量':>10}"
    print(f'\n{"="*80}')
    print('消融实验汇总')
    print('='*80)
    print(header)
    print('-'*80)

    full_mae = results['Full'][0][0]
    for name, (metrics, n_params) in results.items():
        mae, mse, rmse, mape, smape, r2 = metrics
        delta = f'(+{mae-full_mae:.4f})' if name != 'Full' else ''
        print(f'{name:<12} {mae:>8.4f} {mse:>8.4f} {rmse:>8.4f} '
              f'{mape:>7.2f}% {smape:>7.2f}% {r2:>8.4f} {n_params:>10,} {delta}')
    print('='*80)


def save_csv(results, save_path):
    with open(save_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['变体', '描述', 'MAE', 'MSE', 'RMSE', 'MAPE(%)',
                         'SMAPE(%)', 'R²', '参数量', 'MAE相对Full'])
        full_mae = results['Full'][0][0]
        for name, (metrics, n_params) in results.items():
            mae, mse, rmse, mape, smape, r2 = metrics
            delta = mae - full_mae
            writer.writerow([
                name, VARIANT_DESC[name],
                f'{mae:.6f}', f'{mse:.6f}', f'{rmse:.6f}',
                f'{mape:.4f}', f'{smape:.4f}', f'{r2:.6f}',
                n_params, f'{delta:+.6f}'
            ])
    print(f'\nCSV已保存: {save_path}')


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser('消融实验')

    # 数据
    parser.add_argument('--data', type=str, default='ETTh1')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--features', type=str, default='MS')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)

    # 模型
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_ff', type=int, default=256)
    parser.add_argument('--factor', type=int, default=5)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--output_attention', action='store_true', default=False)

    # 训练
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--lradj', type=str, default='cosine')

    # NR-TS
    parser.add_argument('--noise_std', type=float, default=0.01)
    parser.add_argument('--mask_ratio', type=float, default=0.05)

    # 设备
    parser.add_argument('--use_gpu', action='store_true', default=False)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--checkpoints', type=str, default='./checkpoints')

    # 消融配置
    parser.add_argument('--ablation_variants', type=str, default='all',
                        help='逗号分隔的变体名，或"all"')
    parser.add_argument('--result_dir', type=str, default='./results/ablation')
    parser.add_argument('--num_workers', type=int, default=0)

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()

    # 设备
    if args.use_gpu and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    elif args.use_gpu and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f'Device: {device}')

    # 确定运行哪些变体
    if args.ablation_variants == 'all':
        variants_to_run = VARIANTS
    else:
        names = [v.strip() for v in args.ablation_variants.split(',')]
        variants_to_run = [(n, use_nrts) for (n, use_nrts) in VARIANTS if n in names]

    results = {}
    for variant_name, use_nrts in variants_to_run:
        metrics, n_params = run_variant(args, variant_name, use_nrts, device)
        results[variant_name] = (metrics, n_params)

    # 输出汇总
    print_table(results)

    # 保存CSV
    os.makedirs(args.result_dir, exist_ok=True)
    csv_path = os.path.join(
        args.result_dir,
        f'ablation_{args.data}_pred{args.pred_len}.csv'
    )
    save_csv(results, csv_path)
