import os
import time
import warnings
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from torch import optim
from exp.exp_basic import Exp_Basic

from utils.data_provider import data_provider
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.dtw_metric import accelerated_dtw
from utils.metrics import metric

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_sets, data_loaders = data_provider(self.args, flag)
        return data_sets, data_loaders

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion
    
    def vali(self, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():                   
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)


        total_loss = np.sum(total_loss)
        self.model.train()
        return total_loss
    
    def train(self, setting):
        train_sets, train_loaders = self._get_data(flag='train')
        vali_sets, vali_loaders = self._get_data(flag='val')
        # add the pre-train model
        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()    
        train_steps = sum(len(loader) for loader in train_loaders)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            # every epoch train all train series
            for train_loader in train_loaders:
                for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                    iter_count += 1
                    model_optim.zero_grad()
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                    # create a predict length zero tenso    r
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    # add the label data to the zero tensor
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                    # encoder - decoder
                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                            f_dim = 0
                            outputs = outputs[:, -self.args.pred_len:, f_dim:]
                            batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                            loss = criterion(outputs, batch_y)
                            train_loss.append(loss.item())
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())

                    if (i + 1) % 100 == 0:
                        print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                        speed = (time.time() - time_now) / iter_count
                        left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                        print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                        iter_count = 0
                        time_now = time.time()

                    if self.args.use_amp:
                        scaler.scale(loss).backward()
                        scaler.step(model_optim)
                        scaler.update()
                    else:
                        loss.backward()
                        model_optim.step()
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)

            vali_loss = []

            for vali_loader in vali_loaders:
                v_loss = self.vali(vali_loader, criterion)
                vali_loss.append(v_loss)
            vali_loss = np.average(vali_loss)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model
                
    def test(self, setting, test=1):
        test_sets, test_loaders = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        self.model.eval()
        criterion = self._select_criterion()

        with torch.no_grad():
            for dataset_index, test_loader in enumerate(test_loaders):
                total_loss = []
                preds = []
                trues = []
                folder_path = f'./test_results/{setting}/dataset_{dataset_index}/'
                if not os.path.exists(folder_path):
                    os.makedirs(folder_path)

                for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)

                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                    # decoder input
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                    # encoder - decoder
                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = 0
                    outputs = outputs[:, -self.args.pred_len:, :]
                    batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                    outputs = outputs.detach().cpu().numpy()
                    batch_y = batch_y.detach().cpu().numpy()
                    if test_sets[dataset_index].scale and self.args.inverse:
                        shape = outputs.shape
                        outputs = test_sets[dataset_index].inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        batch_y = test_sets[dataset_index].inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)
            
                    outputs = outputs[:, :, f_dim:]
                    batch_y = batch_y[:, :, f_dim:]

                    pred = outputs
                    true = batch_y

                    preds.append(pred)
                    trues.append(true)

                    pred_tensor = torch.tensor(outputs)
                    true_tensor = torch.tensor(batch_y)
                    loss = criterion(pred_tensor, true_tensor)
                    total_loss.append(loss)

                    if i % 20 == 0:
                        input = batch_x.detach().cpu().numpy()
                        if test_sets[0].scale and self.args.inverse:
                            shape = input.shape
                            input = test_sets[0].inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        
                        num_features = input.shape[-1]
                        for var_index in range(num_features):
                            gt = np.concatenate((input[0, :, var_index], true[0, :, var_index]), axis=0)
                            pd = np.concatenate((input[0, :, var_index], pred[0, :, var_index]), axis=0)
                            visual(gt, pd, os.path.join(folder_path, f'var_{var_index}_iter_{i}.png'))

                preds = np.concatenate(preds, axis=0)
                trues = np.concatenate(trues, axis=0)
                print('test shape:', preds.shape, trues.shape)
                preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
                trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
                print('test shape:', preds.shape, trues.shape)

                # result save
                folder_path = './results/' + setting + '/'
                if not os.path.exists(folder_path):
                    os.makedirs(folder_path)
                
                # dtw calculation
                if self.args.use_dtw:
                    dtw_list = []
                    manhattan_distance = lambda x, y: np.abs(x - y)
                    for i in range(preds.shape[0]):
                        x = preds[i].reshape(-1,1)
                        y = trues[i].reshape(-1,1)
                        if i % 100 == 0:
                            print("calculating dtw iter:", i)
                        d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                        dtw_list.append(d)
                    dtw = np.array(dtw_list).mean()
                else:
                    dtw = -999
                # 
                total_loss = np.sum(total_loss)
                print('Test Loss: {:.7f}'.format(total_loss))

                mae_per_sample = np.mean(np.mean(np.abs(preds - trues), axis=1), axis=1)

                mae, mse, rmse, mape, mspe = metric(preds, trues)
                print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
                f = open("result_long_term_forecast.txt", 'a')
                f.write(setting + "  \n")
                f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
                f.write('\n')
                f.write('\n')
                f.close()

                np.save(folder_path + f'dataset_{dataset_index}_metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
                np.save(folder_path + f'dataset_{dataset_index}_pred.npy', preds)
                np.save(folder_path + f'dataset_{dataset_index}_true.npy', trues)
                np.save(folder_path + f'dataset_{dataset_index}_mae.npy', mae_per_sample)

        return
    

    def test_autoregressive(self, setting, test=1):
        test_sets, test_loaders = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        self.model.eval()
        with torch.no_grad():
            for dataset_index, test_loader in enumerate(test_loaders):
                preds = []
                trues = []
                folder_path = f'./test_autoregressive_results/{setting}/dataset_{dataset_index}/'
                if not os.path.exists(folder_path):
                    os.makedirs(folder_path)

                current_input = []
                current_input_mark = []
                for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)
                    # 第一个输入为真值
                    if i == 0:
                        current_input = batch_x
                        preds.append(current_input.detach().cpu().numpy().squeeze(0))
                        trues.append(current_input.detach().cpu().numpy().squeeze(0))
                    current_input_mark = batch_x_mark
                    # decoder input
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                    outputs = self.model(current_input, current_input_mark, dec_inp, batch_y_mark)

                    first_pred_value = outputs[:, 0:1, :]
                    #first_pred_value = first_pred_value.unsqueeze(1)
                    preds.append(first_pred_value.detach().cpu().numpy().squeeze(0))

                    current_input = torch.cat([current_input[:, 1:, :], first_pred_value], dim=1)
                    current_input = current_input.to(self.device)

                    trues.append(batch_y[:, 0:1, :].detach().cpu().numpy().squeeze(0))

                preds = np.concatenate(preds, axis=0)
                trues = np.concatenate(trues, axis=0)

                num_features = preds.shape[-1]
                for var_index in range(num_features):
                    gt = trues[:, var_index]
                    pd = preds[:, var_index]
                    visual(gt, pd, os.path.join(folder_path, f'var_{var_index}.png'))
                preds_mean = np.mean(preds, axis=1)
                trues_mean = np.mean(trues, axis=1)
                visual(trues_mean, preds_mean, os.path.join(folder_path, 'Variate_mean.png'))
                # 计算误差和保存结果
                mae, mse, rmse, mape, mspe = metric(preds, trues)
                print('mse:{}, mae:{}'.format(mse, mae))
                f = open("result_autoregressive_forecast.txt", 'a')
                f.write(setting + "  \n")
                f.write('mse:{}, mae:{}'.format(mse, mae))
                f.write('\n')

                np.save(folder_path + f'dataset_{dataset_index}_metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
                np.save(folder_path + f'dataset_{dataset_index}_pred.npy', preds)
                np.save(folder_path + f'dataset_{dataset_index}_true.npy', trues)

        return
