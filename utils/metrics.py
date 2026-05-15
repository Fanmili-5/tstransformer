import numpy as np


def MAE(pred, true):
    """平均绝对误差"""
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    """均方误差"""
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    """均方根误差"""
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true, eps=1e-8):
    """平均绝对百分比误差"""
    return np.mean(np.abs((pred - true) / (np.abs(true) + eps))) * 100


def SMAPE(pred, true, eps=1e-8):
    """对称平均绝对百分比误差"""
    return np.mean(2 * np.abs(pred - true) / (np.abs(pred) + np.abs(true) + eps)) * 100


def R2(pred, true):
    """决定系数 R²"""
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    return 1 - ss_res / (ss_tot + 1e-8)


def metric(pred, true):
    """计算所有评估指标"""
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    smape = SMAPE(pred, true)
    r2 = R2(pred, true)
    return mae, mse, rmse, mape, smape, r2
