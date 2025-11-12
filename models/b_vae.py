import torch
import torch.nn as nn
from layers.VAE_layer import Encoder, Decoder, Encoder2D, Decoder2D

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.encoder = Encoder2D(args.z_dim)
        self.decoder = Decoder2D(args.z_dim)
        self.z_dim = args.z_dim

    def reparameterize(self, mean, log_var):
        std = torch.exp(0.5 * log_var)  # 标准差是 log_var 的指数形式
        eps = torch.randn_like(std)
        return mean + eps * std  # 生成潜在向量

    def forward(self, x):
        mean, log_var = self.encoder(x)  # 编码输入并得到均值和对数方差
        z = self.reparameterize(mean, log_var)  # 应用重参数化技巧
        return self.decoder(z), mean, log_var  # 解码潜在向量并返回重构结果及其均值和方差