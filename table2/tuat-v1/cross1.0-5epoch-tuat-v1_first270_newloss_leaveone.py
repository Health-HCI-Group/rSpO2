import argparse
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import h5py
import numpy as np
import os
import matplotlib.pyplot as plt
import torch.optim.lr_scheduler as lr_scheduler
from torch.nn import DataParallel
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import random
import warnings
warnings.filterwarnings("ignore")
import sys
sys.path.append('sys_path_code')
from utils import *

os.environ["CUDA_VISIBLE_DEVICES"] = "1"


def from_filtered_to_fit_1(all_predictions_flitered, all_targets, threshold, frame_num=270):
    first_270_targets = all_targets[:frame_num]
    first_270_preds_raw = all_predictions_flitered[:frame_num]

    def fit_func(pred, alpha, beta):
        return alpha * pred + beta

    popt, _ = curve_fit(fit_func, first_270_preds_raw, first_270_targets)
    alpha, beta = popt
    if alpha < threshold:
        return np.full(540, np.mean(all_targets[:frame_num])), alpha
    predictions_fit = alpha * all_predictions_flitered + beta
    predictions_fit = np.clip(predictions_fit, 80, 100)
    predictions_fit_filtered = lowpass_filter(predictions_fit, 0.025, 1)
    predictions_fit = predictions_fit.flatten()

    all_predictions_fit = []
    all_predictions_fit.extend(predictions_fit_filtered)
    return all_predictions_fit, alpha


def main():
    description = "train_1.0_e=15_cross-tuat-v1"
    base_dir = 'base_dir_result'
    parser = argparse.ArgumentParser(description='My Trainer')
    parser.add_argument('--batch-size', type=int, default=500, metavar='N', help='input batch size for training')
    parser.add_argument('--test-batch-size', type=int, default=500, metavar='N', help='input batch size for testing')
    parser.add_argument('--epochs', type=int, default=5, metavar='N', help='number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR', help='learning rate')
    parser.add_argument('--momentum', type=float, default=0.5, metavar='M', help='SGD momentum')
    parser.add_argument('--seed', type=int, default=42, metavar='S', help='random seed')
    parser.add_argument('--log-interval', type=int, default=60, metavar='N', help='how many epochs to wait before logging training status')
    parser.add_argument('--save-dir', type=str, default=base_dir + description, help='directory to save figs and models')
    args = parser.parse_args()
    args.save_model_dir = args.save_dir + '/model'
    args.save_fig_dir = args.save_dir + '/fig'

    if not os.path.exists(args.save_model_dir):
        os.makedirs(args.save_model_dir)
    if not os.path.exists(args.save_fig_dir):
        os.makedirs(args.save_fig_dir)

    py_file_path = os.path.abspath(__file__)
    os.system(f'cp {py_file_path} {args.save_dir}')

    set_random_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    kwargs = {'num_workers': 16, 'pin_memory': True, 'prefetch_factor': 2, 'persistent_workers': True} if torch.cuda.is_available() else {}


    h5_file_path_thu = 'h5_file_path_thu'
    h5_file_path_tuat_v1 = 'h5_file_path_tuat_v1'
    h5_file_path_tuat_v2 = 'h5_file_path_tuat_v2'

    csv_file_path_thu = 'csv_file_path_thu'
    file_list_df_thu = pd.read_csv(csv_file_path_thu, header=None)
    data_keys_thu = file_list_df_thu.iloc[1:111, 0].tolist()

    csv_file_path_tuat_v1 = 'csv_file_path_tuat_v1'
    file_list_df_tuat_v1 = pd.read_csv(csv_file_path_tuat_v1, header=None)
    data_keys_tuat_v1 = file_list_df_tuat_v1.iloc[1:41, 0].tolist()

    csv_file_path_tuat_v2 = 'csv_file_path_tuat_v2'
    file_list_df_tuat_v2 = pd.read_csv(csv_file_path_tuat_v2, header=None)
    data_keys_tuat_v2 = file_list_df_tuat_v2.iloc[1:13, 0].tolist()

    train_losses, test_losses = [], []

    model = PartNet2().to(device)
    criterion = Combined_Loss()

    all_spo2_true = []
    all_spo2_pred_fit = []


    result_h5_file_path = os.path.join(args.save_fig_dir, 'data.h5')

    thu_dataset = NPYDataset(h5_file_path_thu, data_keys_thu)
    tuat_v1_dataset = NPYDataset(h5_file_path_tuat_v1, data_keys_tuat_v1)
    tuat_v2_dataset = NPYDataset(h5_file_path_tuat_v2, data_keys_tuat_v2)

    train_dataset = ConcatDataset([tuat_v2_dataset, thu_dataset])

    all_metrics_spo2_pred_fit = []
    all_metrics_spo2_pred_fit_5 = []

    with h5py.File(result_h5_file_path, 'w') as result_h5_file:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        train_files = []

        model = PartNet2().to(device)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        train_loss_list = []

        for epoch in range(1, args.epochs + 1):
            train_loss = train(args, model, device, train_loader, criterion, optimizer, epoch, train_losses)
            train_loss_list.append(train_loss)
            scheduler.step()
            if epoch == 15:
                torch.save(model.state_dict(), os.path.join(args.save_model_dir, f'epoch=15_model.pt'))
            if epoch == 5:
                torch.save(model.state_dict(), os.path.join(args.save_model_dir, f'epoch=5_model.pt'))

        test_files = data_keys_tuat_v1
        for test_file in test_files:
            test_dataset = NPYDataset(h5_file_path_tuat_v1, [test_file])
            test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, **kwargs)

            spo2_pred_fit, spo2_true, average_loss_spo2_fit, spo2_pred, _ = test(args, model, device, test_loader, criterion, test_losses, epoch=0, test_file=[test_file], flag=0)

            all_spo2_true = []
            all_spo2_pred_fit = []
            all_spo2_pred = []
            all_spo2_true.append(spo2_true)
            all_spo2_pred_fit.append(spo2_pred_fit)
            all_spo2_pred.append(spo2_pred)

            main_key = test_file
            sub_key = 'v01'
            group = result_h5_file.require_group(main_key)
            subgroup = group.require_group(sub_key)
            subgroup.create_dataset('all_spo2_true', data=spo2_true)
            subgroup.create_dataset('all_spo2_pred_fit', data=spo2_pred_fit)
            subgroup.create_dataset('average_loss_spo2_fit', data=average_loss_spo2_fit)
            subgroup.create_dataset('train_loss_list', data=train_loss_list)
            subgroup.create_dataset('all_spo2_pred', data=all_spo2_pred)

            spo2_pred_fit, alpha = from_filtered_to_fit_1(spo2_pred, spo2_true, 0, frame_num=270)
            spo2_pred_fit_5, alpha_5 = from_filtered_to_fit_1(spo2_pred, spo2_true, 0, frame_num=5)
            metrics_spo2_pred_fit = calculate_metrics(spo2_pred_fit, spo2_true)
            metrics_spo2_pred_fit_5 = calculate_metrics(spo2_pred_fit_5, spo2_true)
            all_metrics_spo2_pred_fit.append(metrics_spo2_pred_fit)
            all_metrics_spo2_pred_fit_5.append(metrics_spo2_pred_fit_5)
            baseline270 = np.full(540, np.mean(spo2_true[:270]))
            metrics_baseline270 = calculate_metrics(baseline270, spo2_true)

            group = result_h5_file[main_key]
            subgroup = group[sub_key]
            for key, value in metrics_spo2_pred_fit.items():
                subgroup.create_dataset(key, data=value)

    save_metrics(all_metrics_spo2_pred_fit, args, description, f'270-alpha-threshold-0')
    save_metrics(all_metrics_spo2_pred_fit_5, args, description, f'5-alpha-threshold-0')


if __name__ == '__main__':
    main()