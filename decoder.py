import torch
import torch.nn as nn
import numpy as np
import os, yaml
import csv

from models.b_vae import Model
from utils.tools import visualize_cross_sections_comparison

def load_vae_model(path, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(args).to(device)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()  # 设置模型为评估模式
    return model

def decode_flow_fields(model, latent_space_data):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latent_space_data = torch.tensor(latent_space_data, dtype=torch.float32).to(device)
    with torch.no_grad():
        reconstructed_flow = model.decoder(latent_space_data)
    return reconstructed_flow.cpu().numpy()

class Config:
    def __init__(self, config_path):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

    def __getattr__(self, item):
        return self.config.get(item)
    

if __name__ == '__main__':
    args = Config('reduced_config.yaml')
    model_path = '/home/hhan/time-series/bvae_checkpoints/beta_0.04_zdim_20_0/checkpoint.pth'
    #result = '/home/hhan/time-series/results/long_term_forecast_test_iTransformer_reduction_sl8_ll4_pl8_dm512_nh8_el2_dl1_df1024_fc1_ebtimeF_test_0'
    #result = '/home/hhan/time-series/results/long_term_forecast_test_iTransformer_reduction_sl8_ll4_pl8_dm512_nh8_el2_dl1_df1024_fc1_ebtimeF_test_0'
    result = '/home/hhan/time-series/results/long_term_forecast_test_TimesNet_reduction_sl8_ll4_pl72_dm32_nh8_el3_dl1_df32_fc3_ebtimeF_test_0'
    pred_path = os.path.join(result, 'dataset_0_pred.npy')
    true_path = os.path.join(result, 'dataset_0_true.npy')
    pred = np.load(pred_path) / 1000
    true = np.load(true_path) / 1000

    pred_flattened = pred.reshape(-1, pred.shape[-1])
    true_flattened = true.reshape(-1, true.shape[-1])
    print(pred_flattened.shape)

    z_dim = pred.shape[-1]
    model = load_vae_model(model_path, args)

    indices_to_decode = [19,39,59]
    ''' 
    indices_to_decode = [ 
      15, 47, 79, 111, 143, 175, 207, 239, 271, 303,
    335, 367, 399, 431, 463, 495, 527, 559, 591, 623,
    655, 687, 719, 751, 783, 815, 847, 879, 911, 943,
    975, 1007, 1039, 1071, 1103, 1135, 1167, 1199, 1231, 1263,
    1295, 1327, 1359, 1391, 1423, 1455, 1487, 1519, 1551, 1583,
    1615, 1647, 1679, 1711, 1743, 1775, 1807, 1839, 1871, 1903,
    1935, 1967, 1999, 2031, 2063, 2095, 2127, 2159, 2191, 2223,
    2255, 2287, 2319, 2351, 2383, 2415, 2447, 2479, 2511, 2543,
    2575, 2607, 2639, 2671, 2703, 2735, 2767, 2799, 2831, 2863,
    2895, 2927, 2959, 2991, 3023, 3055, 3087, 3119, 3151, 3183,
    3215, 3247, 3279, 3311, 3343, 3375, 3407, 3439, 3471, 3503,
    3535, 3567, 3599, 3631, 3663, 3695, 3727, 3759, 3791, 3823,
    3855, 3887, 3919, 4416, 4417, 4418, 4419, 4420, 4421, 4422,
    4423, 4424, 4425, 4426, 4427, 4428, 4429, 4430, 4431]
    
    indices_to_decode = [0, 1, 2, 3, 4, 5, 6, 7, 15, 23, 31, 39, 47, 55, 63, 71, 79, 87, 95, 103, 111, 119, 127, 135, 143, 151, 159, 
         167, 175, 183, 191, 199, 207, 215, 223, 231, 239, 247, 255, 263, 271, 279, 287, 295, 303, 
         311, 319, 327, 335, 343, 351, 359, 367, 375, 383, 391, 399, 407, 415, 423, 431, 439, 447, 
         455, 463, 471, 479, 487, 495, 503, 511, 519, 527, 535, 543, 551, 559, 567, 575, 583, 591, 
         599, 607, 615, 623, 631, 639, 647, 655, 663, 671, 679, 687, 695, 703, 711, 719, 727, 735, 
         743, 751, 759, 767, 775, 783, 791, 799, 807, 815, 823, 831, 839, 847]
    '''
    #indices_to_decode = [88, 248, 408, 568, 728, 888, 1048, 1208, 1319] #(0, 1320)
    #indices_to_decode = [39, 199, 359, 519, 679, 839, 999, 1159, 1319] #(0, 1320)
    slice_indices = (50, 50, 30)

    for idx in indices_to_decode:
        pred_vector = pred_flattened[idx]
        true_vector = true_flattened[idx]
        pred_reconstructed_flow = decode_flow_fields(model, pred_vector)
        true_reconstructed_flow = decode_flow_fields(model, true_vector)
        os.makedirs('./paper_comparison', exist_ok=True)
        # iTransformer
        np.save(f'./paper_comparison/pred{idx}.npy', pred_reconstructed_flow)
        np.save(f'./paper_comparison/true{idx}.npy', true_reconstructed_flow)
        # Transformer
        #np.save(f'./paper_comparison/Trans_pred{idx}.npy', pred_reconstructed_flow)
        #np.save(f'./paper_comparison/Trans_true{idx}.npy', true_reconstructed_flow) 


        #print(pred_reconstructed_flow.shape)
        #name = f'./pic_paper/comparison_{idx}.png'
        #save_path = './pic_paper'
        #os.makedirs(save_path, exist_ok=True)

        #visualize_cross_sections_comparison(pred_reconstructed_flow[0, 0], true_reconstructed_flow[0, 0], slice_indices, name)


