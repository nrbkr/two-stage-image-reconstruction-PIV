import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, activation = 'leakyrelu', dropout=False, norm='instance', residual=False, transpose=False):
        super(ConvBlock, self).__init__()
        self.dropout = dropout
        self.residual = residual
        self.activation = activation
        self.transpose = transpose

        if self.dropout:
            self.dropout1 = nn.Dropout2d(p=0.05)
            self.dropout2 = nn.Dropout2d(p=0.05)

        self.norm1 = None
        self.norm2 = None
        if norm == 'batch':
            self.norm1 = nn.BatchNorm2d(out_channels)
            self.norm2 = nn.BatchNorm2d(out_channels)
        elif norm == 'instance':
            self.norm1 = nn.InstanceNorm2d(out_channels, affine=True)
            self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
        elif norm == 'mixed':
            self.norm1 = nn.BatchNorm2d(out_channels, affine=True)
            self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)

        if self.transpose:
            self.conv1 = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.conv2 = nn.ConvTranspose2d(out_channels, out_channels, kernel_size=3, padding=1)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if self.activation == 'relu':
            self.actfun1 = nn.ReLU()
            self.actfun2 = nn.ReLU()
        elif self.activation == 'leakyrelu':
            self.actfun1 = nn.LeakyReLU()
            self.actfun2 = nn.LeakyReLU()
        elif self.activation == 'gelu':
            self.actfun1 = nn.GELU()
            self.actfun2 = nn.GELU()
        elif self.activation == 'elu':
            self.actfun1 = nn.ELU()
            self.actfun2 = nn.ELU()
        elif self.activation == 'selu':
            self.actfun1 = nn.SELU()
            self.actfun2 = nn.SELU()
        elif self.activation == 'tanh':
            self.actfun1 = nn.Tanh()
            self.actfun2 = nn.Tanh()
        elif self.activation == 'sigmoid':
            self.actfun1 = nn.Sigmoid()
            self.actfun2 = nn.Sigmoid()
        elif self.activation == 'silu':
            self.actfun1 = nn.SiLU()
            self.actfun2 = nn.SiLU()

    def forward(self, x):
        ox = x

        x = self.conv1(x)

        if self.dropout:
            x = self.dropout1(x)

        if self.norm1:
            x = self.norm1(x)

        x = self.actfun1(x)

        x = self.conv2(x)

        if self.dropout:
            x = self.dropout2(x)

        if self.norm2:
            x = self.norm2(x)

        if self.residual:
            x[:, 0:min(ox.shape[1], x.shape[1]), :, :] += ox[:, 0:min(ox.shape[1], x.shape[1]), :, :]

        x = self.actfun2(x)

        return x

class LatentBottleneck(nn.Module):
    def __init__(self, flat_dim, latent_dim=0, hidden_dim=1028):
        super().__init__()

        self.flat_dim = flat_dim
        self.latent_dim = latent_dim

        # Linear layer for the full vector (flattened features + additional latent)
        self.fc = nn.Sequential(
            nn.Linear(self.flat_dim + self.latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.flat_dim)
        )

    def forward(self, x, latent_extra=None):
        """
        x: tensor of shape (B, C, H, W)
        latent_extra: tensor of shape (B, latent_dim)
        """
        b, c, h, w = x.size()

        x_flat = x.view(b, -1)  # (B, C*H*W)
        
        if latent_extra is None:
            latent_extra = torch.zeros(b, self.latent_dim, device=x.device)

        # Concatenate latent information
        x_combined = torch.cat([x_flat, latent_extra], dim=1)  # (B, C*H*W + latent_dim)

        # Process and reshape
        # print(f"latent extra {latent_extra.shape}")
        # print(f"x_flat {x_flat.shape}")
        # print(f"x_comb {x_combined.shape}")

        x_processed = self.fc(x_combined)  # (B, C*H*W)
        x_unflat = x_processed.view(b, c, h, w)  # (B, C, H, W)


        # print(f"x_proc {x_processed.shape}")
        # print(f"x_unflat {x_unflat.shape}")

        return x_unflat


class Unet(nn.Module):
    def __init__(self, 
                 n_channel_in=1, 
                 n_channel_out=1, 
                 n_base_channels = 16, 
                 residual=False, 
                 down='conv', 
                 up='tconv', 
                 activation='selu', 
                 norm = 'batch', 
                 output_activation=None,
                 bottleneck_latentVec = False,
                 bottleneck_hiddenDim = 1028,
                 bottleneck_latentDim = 2
                 ):
        super(Unet, self).__init__()

        self.residual = residual
        self.output_activation = output_activation
        self.bottleneck_latentVec = bottleneck_latentVec

        if down == 'maxpool':
            self.down1 = nn.MaxPool2d(kernel_size=2)
            self.down2 = nn.MaxPool2d(kernel_size=2)
            self.down3 = nn.MaxPool2d(kernel_size=2)
            self.down4 = nn.MaxPool2d(kernel_size=2)
        elif down == 'avgpool':
            self.down1 = nn.AvgPool2d(kernel_size=2)
            self.down2 = nn.AvgPool2d(kernel_size=2)
            self.down3 = nn.AvgPool2d(kernel_size=2)
            self.down4 = nn.AvgPool2d(kernel_size=2)
        elif down == 'conv':
            self.down1 = nn.Conv2d(n_base_channels, n_base_channels, kernel_size=2, stride=2, groups=n_base_channels)
            self.down2 = nn.Conv2d(n_base_channels*2, n_base_channels*2, kernel_size=2, stride=2, groups=n_base_channels*2)
            self.down3 = nn.Conv2d(n_base_channels*4, n_base_channels*4, kernel_size=2, stride=2, groups=n_base_channels*4)
            self.down4 = nn.Conv2d(n_base_channels*8, n_base_channels*8, kernel_size=2, stride=2, groups=n_base_channels*8)

        if up == 'bilinear' or up == 'nearest':
            self.up1 = lambda x: nn.functional.interpolate(x, mode=up, scale_factor=2)
            self.up2 = lambda x: nn.functional.interpolate(x, mode=up, scale_factor=2)
            self.up3 = lambda x: nn.functional.interpolate(x, mode=up, scale_factor=2)
            self.up4 = lambda x: nn.functional.interpolate(x, mode=up, scale_factor=2)
        elif up == 'tconv':
            self.up1 = nn.ConvTranspose2d(n_base_channels*8, n_base_channels*8, kernel_size=2, stride=2, groups=n_base_channels*8)
            self.up2 = nn.ConvTranspose2d(n_base_channels*4, n_base_channels*4, kernel_size=2, stride=2, groups=n_base_channels*4)
            self.up3 = nn.ConvTranspose2d(n_base_channels*2, n_base_channels*2, kernel_size=2, stride=2, groups=n_base_channels*2)
            self.up4 = nn.ConvTranspose2d(n_base_channels, n_base_channels, kernel_size=2, stride=2, groups=n_base_channels)

        # Encoder
        self.conv1 = ConvBlock(n_channel_in, n_base_channels, activation = activation, norm = norm)
        self.conv2 = ConvBlock(n_base_channels, n_base_channels*2, activation = activation, norm = norm)
        self.conv3 = ConvBlock(n_base_channels*2, n_base_channels*4, activation = activation, norm = norm)
        self.conv4 = ConvBlock(n_base_channels*4, n_base_channels*8, activation = activation, norm = norm)

        # Bottleneck
        if self.bottleneck_latentVec is False:
            self.bottleneck = ConvBlock(n_base_channels*8, n_base_channels*8, activation = activation, norm = norm)
        else:
            self.bottleneck = LatentBottleneck(n_base_channels*8*8*8, latent_dim = bottleneck_latentDim, hidden_dim = bottleneck_hiddenDim)
        
        # Decoder
        self.conv6 = ConvBlock(2 * n_base_channels*8, n_base_channels*4, activation = activation, norm = norm)
        self.conv7 = ConvBlock(2 * n_base_channels*4, n_base_channels*2, activation = activation, norm = norm)
        self.conv8 = ConvBlock(2 * n_base_channels*2, n_base_channels, activation = activation, norm = norm)
        self.conv9 = ConvBlock(2 * n_base_channels, n_channel_out, activation = activation, norm = norm)

        if self.residual:
            self.convres = ConvBlock(n_channel_in, n_channel_out, activation = activation, norm = norm)
        
        if self.output_activation == 'sigmoid':
            self.out_act = nn.Sigmoid()
        elif self.output_activation == 'tanh':
            self.out_act = nn.Tanh()
        elif self.output_activation == 'softplus':
            self.out_act = nn.Softplus()
        elif self.output_activation == 'relu':
            self.out_act = nn.ReLU()
        elif self.output_activation == 'relu_tanh':
            self.out_act = nn.Sequential(nn.ReLU(), nn.Tanh())

    def forward(self, img, meta_vec=None):
        # Encoder
        c0 = img
        c1 = self.conv1(img)
        x = self.down1(c1)
        c2 = self.conv2(x)
        x = self.down2(c2)
        c3 = self.conv3(x)
        x = self.down3(c3)
        c4 = self.conv4(x)
        x = self.down4(c4)
        
        if meta_vec is None:
            x = self.bottleneck(x)
        else:
            x = self.bottleneck(x, meta_vec)
        
        # Decoder
        x = self.up1(x)
        x = torch.cat([x, c4], 1)  
        x = self.conv6(x)
        x = self.up2(x)
        x = torch.cat([x, c3], 1)  
        x = self.conv7(x)
        x = self.up3(x)
        x = torch.cat([x, c2], 1)  
        x = self.conv8(x)
        x = self.up4(x)
        x = torch.cat([x, c1], 1)  
        x = self.conv9(x)
        
        if self.residual:
            x = torch.add(x, self.convres(c0))
        
        if self.output_activation is not None:
            x = self.out_act(x)

        return x
