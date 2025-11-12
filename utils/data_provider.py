import os
import numpy as np
import pandas as pd
import glob
import re
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features



class Dataset_Reduction(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 data_path='ETTh1.csv', scale=True, timeenc=0, 
                 freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        self.flag = flag
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'val', 'test']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        # read all data in a csv file
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        if self.flag == 'test':
            border1 = 0
            border2 = len(df_raw)
        else:
            # spilt train and vali data
            num_train = int(df_raw.shape[0] * 0.7)
            num_vali = df_raw.shape[0] - num_train
            # begin mark and end mark
            border1s = [0, num_train - self.seq_len]
            border2s = [num_train, len(df_raw)]
            # if train, border1 is from border1s[0] to border2s[0] 
            # else from border1s[1] to border2s[1]
            border1 = border1s[0] if self.flag == 'train' else border1s[1]
            border2 = border2s[0] if self.flag == 'train' else border2s[1]
        # get the dataframe without time
        cols_data = df_raw.columns[1:]
        df_data = df_raw[cols_data]

        if self.scale and self.flag != 'test':
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
        
        # get the time data
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['second'] = df_stamp.date.apply(lambda row: row.second, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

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
    


data_dict = {
    'reduction': Dataset_Reduction
}

def data_provider(args, flag):
    Data = data_dict[args.data]
    # type of time embed
    timeenc = 0 if args.embed != 'timeF' else 1

    # shuffle or not
    shuffle_flag = False
    drop_last = False
    batch_size = args.batch_size
    test_batch_size = args.test_batch_size
    freq = args.freq

    data_sets = []
    data_loaders = []
    if flag == 'test':
        for data_path in args.test_data_path:
            data_set = Data(
                args=args,
                root_path=args.test_root_path,
                data_path=data_path,
                flag=flag,
                size=[args.seq_len, args.label_len, args.pred_len],
                timeenc=timeenc,
                freq=freq
            )
            print(flag, len(data_set))

            data_loader = DataLoader(
                data_set,
                batch_size=test_batch_size,
                shuffle=shuffle_flag,
                num_workers=args.num_workers,
                drop_last=drop_last)

            data_sets.append(data_set)
            data_loaders.append(data_loader)            
    else:
        for data_path in args.train_data_path:
            # For every data path, read the all features' input data and predict data
            data_set = Data(
                args=args,
                root_path=args.train_root_path,
                data_path=data_path,
                flag=flag,
                size=[args.seq_len, args.label_len, args.pred_len],
                timeenc=timeenc,
                freq=freq
            )

            data_loader = DataLoader(
                data_set,
                batch_size=batch_size,
                shuffle=shuffle_flag,
                num_workers=args.num_workers,
                drop_last=drop_last)
            
            data_sets.append(data_set)
            data_loaders.append(data_loader)

    return data_sets, data_loaders