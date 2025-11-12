import torch
import torch.nn as nn
import numpy as np
import os, yaml
import csv

from models.b_vae import Model
from models import iTransformer, b_vae

def load_vae_model(path, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(args).float().to(device)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()  # 设置模型为评估模式
    return model

def encode_flow_fields(model, root_dir, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    for condition_dir in os.listdir(root_dir):
        condition_path = os.path.join(root_dir, condition_dir)
        if os.path.isdir(condition_path):
            output_file = os.path.join(output_dir, condition_dir + '.csv')
            with open(output_file, 'w', newline='') as csvfile:
                csvwriter = csv.writer(csvfile)
                csvwriter.writerow(['date'] + ['z_dim_{}'.format(i) for i in range(model.encoder.z_dim)])
                
                # 获取所有文件名，并按照时间顺序排序
                files = [f for f in os.listdir(condition_path) if f.endswith('.npy')]
                files.sort(key=lambda f: float(f.split('_')[1][:-5]))  # 去掉 's.npy'
                
                for file in files:
                    file_path = os.path.join(condition_path, file)
                    data = np.load(file_path)
                    data = torch.tensor(data, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                    with torch.no_grad():
                        mean, _ = model.encoder(data)
                    z = mean.squeeze().cpu().numpy()

                    # 使用文件名中的时间戳
                    timestamp_str = os.path.splitext(file)[0].split('_')[1]
                    timestamp = float(timestamp_str[:-1])  # 提取时间并转换为浮点数

                    # 转换为 pd.to_datetime 可识别的格式
                    hours = int(timestamp // 3600)
                    minutes = int((timestamp % 3600) // 60)
                    seconds = int(timestamp % 60)
                    timestamp_str_with_unit = f"{hours:02}:{minutes:02}:{seconds:02}"  # 转换为格式 "HH:MM:SS"

                    # 将 z 的值乘以 1000
                    z_scaled = z * 1000

                    # 写入 CSV 文件
                    csvwriter.writerow([timestamp_str_with_unit] + list(z_scaled))
                print(f'Saved encoded flow field to {output_file}')

class Config:
    def __init__(self, config_path):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

    def __getattr__(self, item):
        return self.config.get(item)
    
if __name__ == '__main__':
    args = Config('reduced_config.yaml')
    setting = f'beta_{args.beta}_zdim_{args.z_dim}_0'
    model_path = os.path.join(args.checkpoints, setting, 'checkpoint.pth')
    train_dirs = '/HOME/scw6di9/run/data/train'  # 替换为实际流场数据路径
    test_dirs = '/HOME/scw6di9/run/data/test'
    train_output = f'/HOME/scw6di9/run/data/train_{setting}'  # 替换为实际输出路径
    test_output = f'/HOME/scw6di9/run/data/test_{setting}'
    if not os.path.exists(train_output):
        os.makedirs(train_output)
    if not os.path.exists(test_output):
        os.makedirs(test_output)
    model = load_vae_model(model_path, args)
    encode_flow_fields(model, train_dirs, train_output)
    encode_flow_fields(model, test_dirs, test_output)
    