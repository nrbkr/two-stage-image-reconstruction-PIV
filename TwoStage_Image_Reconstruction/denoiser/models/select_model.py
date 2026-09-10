from .DownsampledUNet import DownsampledUNet
from .restormer import Restormer
from .unet import Unet
from .SwinIR import SwinIR
from torchinfo import summary
import torch
import json

def select_model(hparams, downsample_factor = 1, print_summary = False):

    # Set U-Net as default
    if not 'core_arch' in hparams:
        core_arch = 'UNet'
    else:
        core_arch = hparams['core_arch']
    # if not 'patch_size' in hparams:
    #     ps = 128
    # else:
    #     ps = hparams['patch_size']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # print(hparams)
    if core_arch == "UNet":
        # Set default parameters for U-Net based on testing
        hparams_UNet = {
            'activation':'leakyrelu',
            'norm':'instance',
            'output_activation':None,
            'n_base_channels':16,
            'bottleneck_latentVec':False
        }
        
        if 'activation' in hparams:
            hparams_UNet['activation'] = hparams['activation']
        if 'norm' in hparams:
            hparams_UNet['norm'] = hparams['norm']
        if 'output_activation' in hparams:
            hparams_UNet['output_activation'] = hparams['output_activation']
        if 'n_base_channels' in hparams:
            hparams_UNet['n_base_channels'] = hparams['n_base_channels']
        if 'bottleneck_latentVec' in hparams:
            hparams_UNet['bottleneck_latentVec'] = hparams['bottleneck_latentVec']
        # print(hparams_UNet)
        
        core_net = Unet(activation = hparams_UNet['activation'],
                        norm = hparams_UNet['norm'],
                        output_activation = hparams_UNet['output_activation'],
                        n_base_channels = hparams_UNet['n_base_channels'],
                        bottleneck_latentVec = hparams_UNet['bottleneck_latentVec']
                        )

    elif core_arch == "Restormer":
        core_net = Restormer(
            inp_channels=1,
            out_channels=1,
            dim=32,
            num_blocks=[2, 4, 4, 4],
            num_refinement_blocks=2,
            heads=[1, 1, 2, 4],
            ffn_expansion_factor=2.0,
        )
    elif core_arch == "Restormer_light":
        core_net = Restormer(
            dim=16,                            
            num_blocks=[2, 2, 2, 2],           
            heads=[1, 2, 2, 4],                
            ffn_expansion_factor=1.5,          
            num_refinement_blocks=1            
        )

    elif core_arch == "SwinIR":
        core_net = SwinIR()
    elif core_arch == "SwinIR_light":
        core_net = SwinIR(
            embed_dim = 48,
            mlp_ratio = 2,
            )
    else:
        print(f"core_arch {core_arch} not recognised")
        return 0
    
    if 'downsample_factor' in hparams:
        downsample_factor = hparams['downsample_factor']
        
    if downsample_factor > 1:
        model = DownsampledUNet(core_net, downsample_factor=downsample_factor).to(device)
        print(f"{core_arch} selected with downsample factor {downsample_factor}")
    elif downsample_factor == 1:
        model = core_net.to(device)
        print(f"{core_arch} without downsampling selected")

    if print_summary:
        summary(model)
    return model

def load_model_from_json(json_file):
    
    json_dir = json_file.parent
    with open(json_file) as json_file:
        hparams_json = json.load(json_file)
    model = select_model(hparams_json) 
    
    weights2load = json_dir / hparams_json["weights"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(weights2load, map_location = device))
    model.to(device)
    return model