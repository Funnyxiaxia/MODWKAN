# coding: utf-8
import argparse
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
import random
import numpy as np
import os

# Fix random seeds for reproducibility
seed = 2021
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

parser = argparse.ArgumentParser(description='MODWKAN')

# Basic configuration
parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                    help='Task type, options: [long_term_forecast]')
parser.add_argument('--is_training', type=int, required=True, default=1, help='Training status (1: train, 0: test)')
parser.add_argument('--model_id', type=str, required=True, default='test', help='Unique model identifier')
parser.add_argument('--model', type=str, required=True, default='MODWKAN', help='Model name')

# Data loading configuration
parser.add_argument('--data', type=str, required=True, default='ETTm1', help='Dataset type')
parser.add_argument('--root_path', type=str, default='./data/ETT/', help='Root path of data files')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='Data filename')
parser.add_argument('--features', type=str, default='M',
                    help='Forecast task type, options: [M, S, MS]; M: multivariate->multivariate, S: univariate->univariate, MS: multivariate->univariate')
parser.add_argument('--target', type=str, default='OT', help='Target feature for S or MS tasks')
parser.add_argument('--freq', type=str, default='h',
                    help='Time feature encoding frequency, options: [s:second, t:minute, h:hour, d:day, b:business day, w:week, m:month]')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='Path to save model checkpoints')

# Forecast task configuration
parser.add_argument('--seq_len', type=int, default=96, help='Input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='Start token length')
parser.add_argument('--pred_len', type=int, default=96, help='Prediction sequence length')
parser.add_argument('--inverse', action='store_true', help='Whether to inverse normalize outputs', default=False)
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', 
                    help='Reserved for data loader compatibility, not actually used')

# Model structure configuration
parser.add_argument('--enc_in', type=int, default=7, help='Encoder input dimension')
parser.add_argument('--dec_in', type=int, default=7, help='Decoder input dimension')
parser.add_argument('--c_out', type=int, default=7, help='Output dimension')
parser.add_argument('--d_model', type=int, default=16, help='Model feature dimension')
parser.add_argument('--d_ff', type=int, default=32, help='Feed-forward network dimension')
parser.add_argument('--dropout', type=float, default=0.1, help='Dropout probability')
parser.add_argument('--embed', type=str, default='timeF',
                    help='Time feature encoding method, options: [timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='Activation function')
parser.add_argument('--use_norm', type=int, default=1, help='Whether to use normalization (1: yes, 0: no)')
parser.add_argument('--iteration_layers', type=int, default=2, help='Number of decomposition-mixing iterations (L)')

# MODWT configuration
parser.add_argument('--wavelet_levels', type=int, default=2, help='Number of wavelet decomposition levels')
parser.add_argument('--wavelet', type=str, default='db4', 
                    help='Wavelet basis type, options: [db4, sym5, coif3, haar]')

# KAN network configuration
parser.add_argument('--base_kan_order', type=int, default=0, help='Base polynomial order for KAN')
parser.add_argument('--high_freq_kan_bias', type=int, default=2, 
                    help='Order bias for KAN handling high-frequency detail coefficients')
parser.add_argument('--kan_drop_type', type=str, default='None', help='KAN dropout type: None, dropkanpa (post-activation), dropkanps (post-spline)')
parser.add_argument('--kan_drop_prob', type=float, default=0.05, help='Dropout probability for KAN')

# TILDE-Q loss configuration
parser.add_argument('--use_tildeq', action='store_true', help='Whether to use TILDE-Q loss', default=True)
parser.add_argument('--tildeq_alpha', type=float, default=0.5, help='Weight balancing amplitude shift loss and phase loss')
parser.add_argument('--tildeq_gamma', type=float, default=0.01, help='Weight for amplitude consistency loss')

# Training optimization configuration
parser.add_argument('--num_workers', type=int, default=10, help='Number of data loading workers')
parser.add_argument('--itr', type=int, default=1, help='Number of experiment repetitions')
parser.add_argument('--train_epochs', type=int, default=10, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=16, help='Training batch size')
parser.add_argument('--patience', type=int, default=10, help='Patience for early stopping')
parser.add_argument('--learning_rate', type=float, default=0.001, help='Base learning rate for optimizer')
parser.add_argument('--des', type=str, default='test', help='Experiment description')
parser.add_argument('--loss', type=str, default='MSE', help='Loss function type')
parser.add_argument('--lradj', type=str, default='TST', help='Learning rate adjustment strategy')
parser.add_argument('--pct_start', type=float, default=0.2, help='Percentage of epochs for learning rate warm-up')
parser.add_argument('--use_amp', action='store_true', help='Whether to use automatic mixed precision training', default=False)
parser.add_argument('--comment', type=str, default='none', help='Additional comment for experiment')


# GPU configuration
parser.add_argument('--use_gpu', type=bool, default=True, help='Whether to use GPU')
parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
parser.add_argument('--use_multi_gpu', action='store_true', help='Whether to use multiple GPUs', default=False)
parser.add_argument('--devices', type=str, default='0,1', help='List of multi-GPU device IDs')

args = parser.parse_args()

# Automatically determine GPU availability
args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

# Handle multi-GPU configuration
if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')
    args.device_ids = [int(id_) for id_ in device_ids]
    args.gpu = args.device_ids[0]

print('Experiment parameter configuration:')
print(args)

# Task type mapping
if args.task_name == 'long_term_forecast':
    Exp = Exp_Long_Term_Forecast
else:
    raise ValueError(f"Unsupported task type: {args.task_name}")

# Training process
if args.is_training:
    for ii in range(args.itr):
        # Experiment identifier string
        setting = (f'{args.task_name}_{args.model_id}_{args.comment}_{args.model}_{args.data}_'
                   f'sl{args.seq_len}_pl{args.pred_len}_dm{args.d_model}_'
                   f'wl{args.wavelet_levels}_wt{args.wavelet}_'
                   f'kan{args.base_kan_order}+{args.high_freq_kan_bias}_'
                   f'il{args.iteration_layers}_eb{args.embed}_des{args.des}_itr{ii}')

        exp = Exp(args)
        print(f'>>>>>>>Starting training: {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>')
        exp.train(setting)

        print(f'>>>>>>>Starting testing: {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        exp.test(setting)
        torch.cuda.empty_cache()
else:
    # Testing only process
    ii = 0
    setting = (f'{args.task_name}_{args.model_id}_{args.comment}_{args.model}_{args.data}_'
               f'sl{args.seq_len}_pl{args.pred_len}_dm{args.d_model}_'
               f'wl{args.wavelet_levels}_wt{args.wavelet}_'
               f'kan{args.base_kan_order}+{args.high_freq_kan_bias}_'
               f'il{args.iteration_layers}_eb{args.embed}_des{args.des}_itr{ii}')

    exp = Exp(args)
    print(f'>>>>>>>Starting testing: {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    exp.test(setting, test=1)
    torch.cuda.empty_cache()