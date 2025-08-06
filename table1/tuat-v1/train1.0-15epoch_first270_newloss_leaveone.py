import argparse
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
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
import sys
import sys
sys.path.append('path/code')
from utils import *
import warnings
warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

def main():
    description = "train_1.0_e=15_intra-tuat-v1"
    base_dir = 'path/result/'
    parser = argparse.ArgumentParser(description='My Trainer')
    parser.add_argument('--batch-size', type=int, default=500, metavar='N', help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=500, metavar='N', help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=15, metavar='N', help='number of epochs to train (default: 10)')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR', help='learning rate (default: 0.001)')
    parser.add_argument('--momentum', type=float, default=0.5, metavar='M', help='SGD momentum (default: 0.5)')
    parser.add_argument('--seed', type=int, default=42, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=60, metavar='N', help='how many epochs to wait before logging training status')
    parser.add_argument('--save-dir', type=str, default=base_dir+description, help='directory to save figs and models')
    args = parser.parse_args()
    args.save_model_dir = args.save_dir+'/model'
    args.save_fig_dir = args.save_dir+'/fig'

    if not os.path.exists(args.save_model_dir):
        os.makedirs(args.save_model_dir)
    if not os.path.exists(args.save_fig_dir):
        os.makedirs(args.save_fig_dir)
    
    py_file_path = os.path.abspath(__file__)
    os.system(f'cp {py_file_path} {args.save_model_dir}')        

    

    set_random_seed(args.seed)
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # # Assuming data loading and model initialization as in your script
    # kwargs = {'num_workers': 1, 'pin_memory': True} if torch.cuda.is_available() else {}
    
    kwargs = {'num_workers': 16, 'pin_memory': True, 'prefetch_factor': 2, 'persistent_workers': True} if torch.cuda.is_available() else {}

    h5_file_path = 'h5_file_path'

    csv_file_path ='csv_path'
    file_list_df = pd.read_csv(csv_file_path, header=None)
    data_keys = file_list_df.iloc[1:41, 0].tolist()
    train_losses, test_losses = [], []
    print(f"Train files: {data_keys}")


    model = PartNet2().to(device)
    # model = DataParallel(model)
    criterion = Combined_Loss()

    all_spo2_true = []
    all_spo2_pred_fit = []

    
    result_h5_file_path = os.path.join(args.save_fig_dir, 'data.h5')


    # Load all data into the dataset
    full_dataset = NPYDataset(h5_file_path=h5_file_path, data_keys=data_keys)
    
    all_metrics_spo2_pred_fit = []
    
    with h5py.File(result_h5_file_path, 'w') as result_h5_file:
        
        for id in range(1, 41):
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            random.seed(args.seed)
            train_files = []
            test_files = []
            train_indices = []
            test_indices = []
            
            for index, row in file_list_df.iterrows():
                if row[1] == id:  
                    test_indices.append(index)
                    test_files.append(row[0])

                else:
                    train_indices.append(index)
                    train_files.append(row[0])

            
            print(f"Test files: {test_files} ; Len of Train files: {len(train_files)} ; Len of Test files: {len(test_files)}")

            # Get subset of the dataset for training and testing
            train_dataset = full_dataset.get_subset(train_indices)


            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)

            
            print(train_indices, test_indices)
            
            model = PartNet2().to(device)
            model.apply(weight_init)
            
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
            train_loss_list = []
            
            for epoch in range(1, args.epochs + 1):
                
                train(args, model, device, train_loader, criterion, optimizer, epoch, train_losses)
                scheduler.step()
                # save last model   
                if epoch==12:
                    torch.save(model.state_dict(), os.path.join(args.save_model_dir, f'{id}_epoch=12_model.pt'))
                if epoch==15:
                    torch.save(model.state_dict(), os.path.join(args.save_model_dir, f'{id}_epoch=15_model.pt'))


            all_spo2_true = []
            all_spo2_pred_fit = []
            all_spo2_pred_raw = []
            all_average_loss_spo2_fit = []
            all_spo2_pred_fit_5 = []

            for i, test_key in enumerate(test_files):
                test_file = [test_key]
                test_dataset = NPYDataset( h5_file_path, test_file)
                test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, **kwargs)
                
                spo2_pred_fit, spo2_true, average_loss_spo2_fit, spo2_pred_raw,spo2_pred_fit_5 = test(args, model, device, test_loader, criterion, test_losses, epoch=0, test_file=test_file, flag=i)
                
                all_spo2_true.append(spo2_true)
                all_spo2_pred_fit.append(spo2_pred_fit)
                all_spo2_pred_raw.append(spo2_pred_raw)
                all_average_loss_spo2_fit.append(average_loss_spo2_fit)
                all_spo2_pred_fit_5.append(spo2_pred_fit_5)
                

                group = result_h5_file.create_group(test_key)
                group.create_dataset('all_spo2_true', data=spo2_true)
                group.create_dataset('all_spo2_pred_fit', data=spo2_pred_fit)
                group.create_dataset('all_average_loss_spo2_fit', data=all_average_loss_spo2_fit)
                group.create_dataset('all_spo2_pred_raw', data=spo2_pred_raw)
                group.create_dataset('all_spo2_pred_fit_5', data=spo2_pred_fit_5)
                


            all_metrics_spo2_pred_fit = []
            all_metrics_spo2_pred_fit_5 = []

            for i in range(len(test_files)):
                metrics_spo2_pred_fit = calculate_metrics(all_spo2_pred_fit[i], all_spo2_true[i])
                metrics_spo2_pred_fit_5 = calculate_metrics(all_spo2_pred_fit_5[i], all_spo2_true[i])
                all_metrics_spo2_pred_fit.append(metrics_spo2_pred_fit)
                all_metrics_spo2_pred_fit_5.append(metrics_spo2_pred_fit_5)
                group = result_h5_file[test_files[i]]
                for key, value in metrics_spo2_pred_fit.items():
                    group.create_dataset(key, data=value)
                for key, value in metrics_spo2_pred_fit_5.items():
                    group.create_dataset(key+'_5', data=value)

    save_metrics(all_metrics_spo2_pred_fit,args,description,270)
    save_metrics(all_metrics_spo2_pred_fit_5,args,description,5)



if __name__ == '__main__':
    main()
                