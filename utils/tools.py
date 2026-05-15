import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class EarlyStopping:
    """早停：当验证集损失不再改善时停止训练"""

    def __init__(self, patience=7, verbose=False, delta=0, save_path='checkpoint.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.save_path = save_path

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'Validation loss improved ({self.val_loss_min:.6f} → {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), self.save_path)
        self.val_loss_min = val_loss


def adjust_learning_rate(optimizer, epoch, args):
    """学习率调度：余弦退火 or 阶梯衰减"""
    if args.lradj == 'cosine':
        # 余弦退火
        lr = args.learning_rate * 0.5 * (
            1 + np.cos(np.pi * epoch / args.train_epochs)
        )
    elif args.lradj == 'step':
        # 每2个epoch衰减为原来的0.5
        lr = args.learning_rate * (0.5 ** (epoch // 2))
    elif args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** epoch)}
        lr = lr_adjust.get(epoch, args.learning_rate)
    else:
        return

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    print(f'Updating learning rate to {lr:.7f}')


def visual(true, preds, name='./figures/pred.pdf'):
    """可视化预测结果 vs 真实值"""
    os.makedirs(os.path.dirname(name), exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.plot(true, label='Ground Truth', linewidth=1.5, color='royalblue')
    plt.plot(preds, label='Prediction', linewidth=1.5, color='tomato', linestyle='--')
    plt.legend(fontsize=12)
    plt.xlabel('Time Steps')
    plt.ylabel('Value')
    plt.title('Time Series Forecasting Results')
    plt.tight_layout()
    plt.savefig(name, bbox_inches='tight', dpi=150)
    plt.close()


def plot_loss_curve(train_losses, val_losses, save_path='./figures/loss.pdf'):
    """绘制训练/验证损失曲线"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label='Train Loss', color='royalblue')
    plt.plot(val_losses, label='Val Loss', color='tomato')
    plt.legend(fontsize=12)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('Training Curve')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
