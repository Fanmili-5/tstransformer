import os
import time
import contextlib
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm

from data_provider.data_factory import data_provider
from models.TSTransformer import TSTransformer
from utils.tools import EarlyStopping, adjust_learning_rate, visual, plot_loss_curve
from utils.metrics import metric
from utils.augmentation import NoiseRobustTrainingStrategy


class Exp_Main:
    """端到端预测实验：训练、验证、测试"""

    def __init__(self, args):
        self.args = args
        self.device = self._get_device()
        self.model = self._build_model().to(self.device)

        # NR-TS数据增强（仅训练时启用）
        self.augmentor = NoiseRobustTrainingStrategy(
            noise_std=args.noise_std,
            mask_ratio=args.mask_ratio,
            enabled=True,
        )

    def _get_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            device = torch.device(f'cuda:{self.args.gpu}')
            print(f'Using GPU: {device}')
        elif self.args.use_gpu and torch.backends.mps.is_available():
            device = torch.device('mps')
            print('Using Apple MPS (M-series GPU)')
        else:
            device = torch.device('cpu')
            print('Using CPU')
        return device

    def _build_model(self):
        model = TSTransformer(self.args)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'Model parameters: {total_params:,}')
        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return optim.Adam(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )

    def _select_criterion(self):
        return nn.MSELoss()

    def _autocast(self):
        """返回适配当前设备的混合精度上下文"""
        if self.device.type == 'mps':
            return contextlib.nullcontext()
        dtype = torch.float16 if self.device.type == 'cuda' else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def vali(self, vali_loader, criterion):
        """验证集评估"""
        self.model.eval()
        total_loss = []
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                with self._autocast():
                    outputs, _ = self.model(batch_x, batch_x_mark)

                # 取预测目标列
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:].float()
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                loss = criterion(outputs, batch_y)
                total_loss.append(loss.item())

        return np.mean(total_loss)

    def train(self, setting):
        """训练流程"""
        train_data, train_loader = self._get_data('train')
        vali_data, vali_loader = self._get_data('val')
        test_data, test_loader = self._get_data('test')

        # 保存路径
        checkpoint_path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(checkpoint_path, exist_ok=True)

        optimizer = self._select_optimizer()
        criterion = self._select_criterion()

        early_stopping = EarlyStopping(
            patience=self.args.patience,
            verbose=True,
            save_path=os.path.join(checkpoint_path, 'checkpoint.pth')
        )

        train_losses, val_losses = [], []

        for epoch in range(self.args.train_epochs):
            self.model.train()
            self.augmentor.set_enabled(True)
            epoch_loss = []
            start_time = time.time()

            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.args.train_epochs}')
            for batch_x, batch_y, batch_x_mark, batch_y_mark in pbar:
                optimizer.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # NR-TS: 训练时添加随机扰动
                batch_x = self.augmentor(batch_x)

                with self._autocast():
                    outputs, _ = self.model(batch_x, batch_x_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:].float()
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                loss = criterion(outputs, batch_y)
                loss.backward()

                # NaN梯度保护：跳过含NaN梯度的step，避免参数被污染
                has_nan_grad = any(
                    p.grad is not None and not torch.isfinite(p.grad).all()
                    for p in self.model.parameters()
                )
                if not has_nan_grad:
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                else:
                    optimizer.zero_grad()

                loss_val = loss.item()
                if torch.isfinite(loss).item():
                    epoch_loss.append(loss_val)
                pbar.set_postfix({'loss': f'{loss_val:.4f}'})

            train_loss = np.mean(epoch_loss)
            vali_loss = self.vali(vali_loader, criterion)
            test_loss = self.vali(test_loader, criterion)

            train_losses.append(train_loss)
            val_losses.append(vali_loss)

            elapsed = time.time() - start_time
            print(f'Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {vali_loss:.4f} | '
                  f'Test: {test_loss:.4f} | Time: {elapsed:.1f}s')

            early_stopping(vali_loss, self.model)

            if early_stopping.early_stop:
                print('Early stopping triggered.')
                break

            adjust_learning_rate(optimizer, epoch + 1, self.args)

        # 绘制损失曲线
        plot_loss_curve(
            train_losses, val_losses,
            save_path=os.path.join(checkpoint_path, 'loss_curve.pdf')
        )

        # 加载最佳模型
        self.model.load_state_dict(
            torch.load(os.path.join(checkpoint_path, 'checkpoint.pth'))
        )
        return self.model

    def test(self, setting, test=False):
        """测试流程"""
        test_data, test_loader = self._get_data('test')

        if test:
            checkpoint_path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
            if os.path.exists(checkpoint_path):
                self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
                print(f'Loaded model from {checkpoint_path}')

        self.model.eval()
        self.augmentor.set_enabled(False)

        preds, trues = [], []

        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)

                with self._autocast():
                    outputs, _ = self.model(batch_x, batch_x_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:].float()
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                preds.append(outputs.cpu().numpy())
                trues.append(batch_y.cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        # 归一化空间指标（论文对比表用这个）
        mae_n, mse_n, rmse_n, mape_n, smape_n, r2_n = metric(preds, trues)

        # 逆标准化
        preds_flat = preds.reshape(-1, preds.shape[-1])
        trues_flat = trues.reshape(-1, trues.shape[-1])
        preds_inv = test_data.inverse_transform(preds_flat).reshape(preds.shape)
        trues_inv = test_data.inverse_transform(trues_flat).reshape(trues.shape)

        # 逆标准化空间指标
        mae, mse, rmse, mape, smape, r2 = metric(preds_inv, trues_inv)

        print(f'\n{"="*50}')
        print(f'Test Results ({setting})')
        print(f'{"="*50}')
        print(f'[归一化] MSE: {mse_n:.4f}  MAE: {mae_n:.4f}  R²: {r2_n:.4f}')
        print(f'[原始值] MSE: {mse:.4f}  MAE: {mae:.4f}  R²: {r2:.4f}')
        print(f'{"="*50}\n')

        # 保存结果
        result_path = os.path.join('./results', setting)
        os.makedirs(result_path, exist_ok=True)
        np.save(os.path.join(result_path, 'pred.npy'), preds_inv)
        np.save(os.path.join(result_path, 'true.npy'), trues_inv)

        # 保存归一化指标（论文用）
        with open(os.path.join(result_path, 'metrics_norm.txt'), 'w') as f:
            f.write('MAE,MSE,RMSE,MAPE,SMAPE,R2\n')
            f.write(f'{mae_n:.6f},{mse_n:.6f},{rmse_n:.6f},{mape_n:.6f},{smape_n:.6f},{r2_n:.6f}\n')

        # 保存逆标准化指标
        with open(os.path.join(result_path, 'metrics.txt'), 'w') as f:
            f.write('MAE,MSE,RMSE,MAPE,SMAPE,R2\n')
            f.write(f'{mae:.6f},{mse:.6f},{rmse:.6f},{mape:.6f},{smape:.6f},{r2:.6f}\n')

        # 可视化前200步预测结果
        visual(
            trues_inv[0, :, -1],
            preds_inv[0, :, -1],
            name=os.path.join(result_path, 'visualization.pdf')
        )

        return mae, mse, rmse, mape, smape, r2
