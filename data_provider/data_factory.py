from torch.utils.data import DataLoader
from data_provider.data_loader import TimeSeriesDataset


def data_provider(args, flag):
    """数据工厂：根据参数返回DataLoader"""
    timeenc = 1 if args.embed == 'timeF' else 0
    shuffle = True if flag == 'train' else False
    drop_last = True if flag == 'train' else False

    dataset = TimeSeriesDataset(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        features=args.features,
        target=args.target,
        scale=True,
        timeenc=timeenc,
        freq=args.freq,
    )

    nw = args.num_workers
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=nw,
        drop_last=drop_last,
        persistent_workers=(nw > 0),
        prefetch_factor=2 if nw > 0 else None,
    )

    return dataset, loader
