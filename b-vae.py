import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import csv
import os, time, yaml
import matplotlib.pyplot as plt
from torch import optim
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.dtw_metric import accelerated_dtw
from utils.metrics import metric
from exp.exp_basic import Exp_Basic

def loss_function(recon_x, x, mean, log_var, beta=1):
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    kl_loss = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp())
    return recon_loss + beta * kl_loss


class FlowFieldDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.file_list = []
        for condition in os.listdir(root_dir):
            condition_dir = os.path.join(root_dir, condition)
            if os.path.isdir(condition_dir):
                for file in os.listdir(condition_dir):
                    if file.endswith('.npy'):
                        self.file_list.append(os.path.join(condition_dir, file))
    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        data = np.load(file_path)
        if data.ndim == 2:
          data = np.expand_dims(data, axis=0)  # → (1, H, W)
        elif data.ndim == 3:
          pass
        data = torch.tensor(data, dtype=torch.float32)
        return data

class Exp_Flow_Reduced(Exp_Basic):
    def __init__(self, args):
        super(Exp_Flow_Reduced, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        # Move model to the correct device (GPU if available)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    
    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def test(self, setting, test=0):
        dataset = FlowFieldDataset(self.args.test_dir)
        test_loader = DataLoader(dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=4)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./bvae_checkpoints/' + setting, 'checkpoint.pth'), weights_only=True))

        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        test_loss = []
        with torch.no_grad():
            for i, (data) in enumerate(test_loader):
                data = data.to(device)
                recon_batch, mean, log_var = self.model(data)  # 使用参数定义的模型
                loss = loss_function(recon_batch, data, mean, log_var, self.args.beta)
                if test:
                    print(f"test loss: {loss}")
                test_loss.append(loss.item())
        test_loss = np.mean(test_loss)

        self.model.train()
        return test_loss

    def train(self, setting):
        dataset = FlowFieldDataset(self.args.train_dir)
        vali_size = int(len(dataset) * self.args.vali_split)
        train_size = len(dataset) - vali_size
        train_dataset, vali_dataset = random_split(dataset, [train_size, vali_size])
        # data loader
        train_loader = DataLoader(train_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=4)
        test_loader = DataLoader(vali_dataset, batch_size=self.args.batch_size, shuffle=False, num_workers=4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        if self.args.use_checkpoint == 1:
            checkpoint_path = os.path.join(path, 'checkpoint.pth')
            if os.path.exists(checkpoint_path):
                print(f"Loading model and optimizer state from checkpoint: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path)
                self.model.load_state_dict(checkpoint)
            else:
                print(f"No checkpoint found at {checkpoint_path}, starting training from scratch.")
        else:
            print("use_checkpoint is set to 0, starting training from scratch.")

        time_now = time.time()  
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()
        
        # train process
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []            
            epoch_time = time.time()
            for i, (data) in enumerate(train_loader):
                iter_count += 1
                data = data.float().to(device)
                model_optim.zero_grad()
                recon_batch, mean, log_var = self.model(data)  # 使用参数定义的模型
                loss = loss_function(recon_batch, data, mean, log_var, self.args.beta)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print(f"\titers: {i+1}, epoch: {epoch+1} | loss: {loss.item()}")
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.mean(train_loss)

            # Validation process
            self.model.eval()
            vali_loss = []
            with torch.no_grad():
                for data in test_loader:
                    data = data.to(device)
                    recon_batch, mean, log_var = self.model(data)
                    loss = loss_function(recon_batch, data, mean, log_var, self.args.beta)
                    vali_loss.append(loss.item())
            vali_loss = np.mean(vali_loss)

            test_loss = self.test(setting)

            print(f"Epoch: {epoch + 1}, Steps: {train_steps} | Train Loss: {train_loss} Vali Loss: {vali_loss} Test Loss: {test_loss}")
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            self.model.train()  # 重新切换回训练模式
            adjust_learning_rate(model_optim, epoch + 1, self.args)
            
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        return self.model

class Config:
    def __init__(self, config_path):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

    def __getattr__(self, item):
        return self.config.get(item)
    
if __name__ == '__main__':

    args = Config('reduced_config.yaml')
    print('Config in experiment:')
    print(args)

    if args.is_training:
        for ii in range(args.itr):
            exp = Exp_Flow_Reduced(args)
            setting = f'{args.data_dim}D_beta_{args.beta}_zdim_{args.z_dim}_{ii}'
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)

    else:
        ii = 0
        setting = f'{args.data_dim}D_beta_{args.beta}_zdim_{args.z_dim}_{ii}'
        exp = Exp_Flow_Reduced(args)
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)

