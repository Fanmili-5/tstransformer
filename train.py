import argparse
import torch
from exp.exp_main import Exp_Main


def get_args():
    parser = argparse.ArgumentParser(description='TSTransformer: 基于Transformer的时间序列预测')

    # 基础配置
    parser.add_argument('--is_training', type=int, default=1, help='1=训练, 0=仅测试')
    parser.add_argument('--model_id', type=str, default='TSTransformer', help='模型标识')

    # 数据配置
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='数据根目录')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='数据文件')
    parser.add_argument('--features', type=str, default='M',
                        help='预测任务: M多变量→多变量, S单变量→单变量, MS多变量→单变量')
    parser.add_argument('--target', type=str, default='OT', help='单变量预测目标列')
    parser.add_argument('--freq', type=str, default='h',
                        help='时间频率: h=小时, t=分钟, d=天, m=月')
    parser.add_argument('--embed', type=str, default='timeF', help='时间编码: timeF/fixed/learned')

    # 序列长度
    parser.add_argument('--seq_len', type=int, default=96, help='输入序列长度')
    parser.add_argument('--label_len', type=int, default=48, help='标签起始长度')
    parser.add_argument('--pred_len', type=int, default=96, help='预测长度')

    # 模型结构
    parser.add_argument('--enc_in', type=int, default=7, help='编码器输入维度')
    parser.add_argument('--dec_in', type=int, default=7, help='解码器输入维度')
    parser.add_argument('--c_out', type=int, default=7, help='输出维度')
    parser.add_argument('--d_model', type=int, default=512, help='模型维度')
    parser.add_argument('--n_heads', type=int, default=8, help='注意力头数')
    parser.add_argument('--e_layers', type=int, default=2, help='编码器层数')
    parser.add_argument('--d_ff', type=int, default=2048, help='FFN中间层维度')
    parser.add_argument('--factor', type=int, default=5, help='稀疏注意力因子')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout率')
    parser.add_argument('--output_attention', action='store_true', help='输出注意力权重')

    # 训练配置
    parser.add_argument('--train_epochs', type=int, default=20, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批大小')
    parser.add_argument('--patience', type=int, default=5, help='早停patience')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='初始学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='L2正则化')
    parser.add_argument('--lradj', type=str, default='cosine', help='学习率调度策略')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader进程数')

    # NR-TS数据增强
    parser.add_argument('--noise_std', type=float, default=0.01, help='训练噪声标准差')
    parser.add_argument('--mask_ratio', type=float, default=0.05, help='随机遮盖比例')

    # 硬件配置
    parser.add_argument('--use_gpu', action='store_true', default=False, help='使用GPU')
    parser.add_argument('--gpu', type=int, default=0, help='GPU编号')

    # 路径配置
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='模型保存路径')

    args = parser.parse_args()
    return args


def main():
    args = get_args()

    # 打印配置
    print('=' * 60)
    print('TSTransformer 时间序列预测')
    print('=' * 60)
    print(f'数据集: {args.data_path}')
    print(f'特征模式: {args.features}')
    print(f'序列长度: {args.seq_len} → 预测长度: {args.pred_len}')
    print(f'd_model: {args.d_model}, n_heads: {args.n_heads}, e_layers: {args.e_layers}')
    print('=' * 60)

    # 实验标识
    setting = (
        f'{args.model_id}_'
        f'{args.data_path.replace(".csv", "")}_'
        f'ft{args.features}_'
        f'sl{args.seq_len}_'
        f'pl{args.pred_len}_'
        f'dm{args.d_model}_'
        f'nh{args.n_heads}_'
        f'el{args.e_layers}'
    )

    exp = Exp_Main(args)

    if args.is_training:
        print(f'\n>>> 开始训练: {setting}')
        exp.train(setting)
        print(f'\n>>> 开始测试: {setting}')
        exp.test(setting)
    else:
        print(f'\n>>> 仅测试: {setting}')
        exp.test(setting, test=True)


if __name__ == '__main__':
    main()
