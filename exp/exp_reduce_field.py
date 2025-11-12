import os
import time
import warnings
import torch
import torch.nn as nn
import numpy as np

from torch import optim
from exp.Exp_Basic import Exp_Basic
from utils.data_provider import data_provider


class Exp_Reduce_Field(Exp_Basic):
    def __init__(self, args):
        super(Exp_Reduce_Field, self).__init__(args)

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
        