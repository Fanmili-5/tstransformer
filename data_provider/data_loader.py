import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class TimeSeriesDataset(Dataset):
    """通用时间序列数据集，支持ETT、Weather等标准数据集"""

    def __init__(self, root_path, data_path, flag='train',
                 seq_len=96, label_len=48, pred_len=96,
                 features='M', target='OT', scale=True,
                 timeenc=1, freq='h'):
        """
        Args:
            root_path: 数据根目录
            data_path: 数据文件名
            flag: 'train' / 'val' / 'test'
            seq_len: 输入序列长度（回看窗口）
            label_len: 标签起始长度（decoder输入重叠部分）
            pred_len: 预测长度
            features: 'M'多变量预测多变量, 'S'单变量预测单变量, 'MS'多变量预测单变量
            target: 目标列名
            scale: 是否标准化
            timeenc: 时间编码方式 0=时间戳特征, 1=周期编码
            freq: 时间频率 'h'小时, 't'分钟, 'd'天
        """
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.flag = flag
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        assert flag in ['train', 'val', 'test']
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        # ETT数据集标准划分：6:2:2
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test

        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        # 选择特征列
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]  # 去掉时间列
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        # 标准化（仅用训练集统计量）
        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # 提取时间戳特征
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp['date'])
        data_stamp = self._time_features(df_stamp, self.freq)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def _time_features(self, df_stamp, freq):
        """提取时间戳特征：月、日、星期、小时、分钟"""
        df = df_stamp.copy()
        features = []
        features.append(df['date'].dt.month.values / 12.0 - 0.5)           # 月
        features.append(df['date'].dt.day.values / 31.0 - 0.5)             # 日
        features.append(df['date'].dt.dayofweek.values / 6.0 - 0.5)        # 星期
        features.append(df['date'].dt.hour.values / 23.0 - 0.5)            # 小时
        if freq in ['t', 'min']:
            features.append(df['date'].dt.minute.values / 59.0 - 0.5)      # 分钟
        return np.stack(features, axis=-1).astype(np.float32)

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
