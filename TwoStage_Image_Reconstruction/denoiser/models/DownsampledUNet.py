import torch.nn as nn
import torch.nn.functional as F

class DownsampledUNet(nn.Module):
    def __init__(self, unet_model, downsample_factor=2, unet_depth=4):
        super().__init__()

        self.downsample_factor = downsample_factor
        self.unet_depth = unet_depth
        self.total_factor = downsample_factor * (2 ** unet_depth)

        self.down = nn.Conv2d(
            in_channels=1, 
            out_channels=1,
            kernel_size=3, 
            stride=downsample_factor, 
            padding=1
        )
        
        self.unet = unet_model
        self.up = nn.Upsample(scale_factor=downsample_factor, mode='bilinear', align_corners=False)

    def forward(self, x):
        # Store original size
        B, C, H, W = x.shape

        # Compute required padding
        pad_h = (self.total_factor - H % self.total_factor) % self.total_factor
        pad_w = (self.total_factor - W % self.total_factor) % self.total_factor
      
        # Pad the image so it becomes divisible by downsample_factor
        x_padded = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        
        x_down = self.down(x_padded)
        # print(f"orig shape of x:{x.shape}")
        # print(f"Padded shape of x:{x_padded.shape}")
        # print(f"UNet inp shape of x:{x_down.shape}")
        # print("Going now into core U-Net\n")
        x_unet = self.unet(x_down)     
        x_up = self.up(x_unet)

        # Crop back to original size
        x_cropped = x_up[:, :, :H, :W]
        return x_cropped