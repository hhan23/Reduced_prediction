import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import math

def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == "cosine":
        lr_adjust = {epoch: args.learning_rate /2 * (1 + math.cos(epoch / args.train_epochs * math.pi))}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss

def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')

def visualize_cross_sections_comparison(pred_flow, true_flow, slice_indices=(0, 0, 0), name='./pic/comparison.pdf'):
    planes = ['xy', 'xz', 'yz']
    fig, axes = plt.subplots(3, 2, figsize=(12, 18))

    for i, (plane, slice_index) in enumerate(zip(planes, slice_indices)):
        if plane == 'xy':
            pred_cross_section = pred_flow[slice_index, :, :]
            true_cross_section = true_flow[slice_index, :, :]
        elif plane == 'xz':
            pred_cross_section = pred_flow[:, slice_index, :]
            true_cross_section = true_flow[:, slice_index, :]
        elif plane == 'yz':
            pred_cross_section = pred_flow[:, :, slice_index]
            true_cross_section = true_flow[:, :, slice_index]
        else:
            raise ValueError("Invalid plane. Choose from 'xy', 'xz', or 'yz'.")

        # Plot predicted flow
        axes[i, 0].imshow(pred_cross_section, cmap='jet')
        axes[i, 0].set_title(f'Predicted Flow - {plane} plane at index {slice_index}')
        fig.colorbar(axes[i, 0].imshow(pred_cross_section, cmap='jet'), ax=axes[i, 0])

        # Plot true flow
        axes[i, 1].imshow(true_cross_section, cmap='jet')
        axes[i, 1].set_title(f'True Flow - {plane} plane at index {slice_index}')
        fig.colorbar(axes[i, 1].imshow(true_cross_section, cmap='jet'), ax=axes[i, 1])

    plt.suptitle('Comparison of Predicted and True Flow Fields Across Different Planes')
    plt.savefig(name)
    plt.close()
