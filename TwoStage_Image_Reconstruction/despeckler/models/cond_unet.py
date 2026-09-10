import torch
import torch.nn as nn
from .FiLM_Generator import FiLMGenerator


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, activation = 'leakyrelu', dropout=False, norm='batch', residual=False, transpose=False):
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


class Unet(nn.Module):
    def __init__(self, 
                 n_channel_in = 1, 
                 n_channel_out = 2, # modified to 2 from initial U-Net structure to account for [dx, dy] --> predicting distortion field
                 n_base_channels = 16, 
                 residual = False, 
                 down = 'conv', 
                 up = 'tconv', 
                 activation = 'selu', 
                 norm = 'batch', 
                 film_enc = False,
                 film_dec = False,
                 film_z_dim = None
                 ):
        super(Unet, self).__init__()

        self.n_base_channels = n_base_channels
        self.residual = residual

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
        self.bottleneck = ConvBlock(n_base_channels*8, n_base_channels*8, activation = activation, norm = norm)

        # Decoder
        self.conv6 = ConvBlock(2 * n_base_channels*8, n_base_channels*4, activation = activation, norm = norm)
        self.conv7 = ConvBlock(2 * n_base_channels*4, n_base_channels*2, activation = activation, norm = norm)
        self.conv8 = ConvBlock(2 * n_base_channels*2, n_base_channels, activation = activation, norm = norm)
        self.conv9 = ConvBlock(2 * n_base_channels, n_base_channels, activation = activation, norm = norm) 
        self.final_conv = nn.Conv2d(n_base_channels, 2, kernel_size=1) 
        # Init with zero distortion field
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

        if self.residual:
            self.convres = ConvBlock(n_channel_in, n_channel_out, activation = activation, norm = norm)

        # FiLM generators (one per encoder scale, one per decoder scale)
        if film_enc is True and film_z_dim is not None:
            self.film_enc1 = FiLMGenerator(film_z_dim, n_base_channels)
            self.film_enc2 = FiLMGenerator(film_z_dim, n_base_channels * 2)
            self.film_enc3 = FiLMGenerator(film_z_dim, n_base_channels * 4)
            self.film_enc4 = FiLMGenerator(film_z_dim, n_base_channels * 8)
        else:
            self.film_enc1 = None
            self.film_enc2 = None
            self.film_enc3 = None
            self.film_enc4 = None
        if film_dec is True and film_z_dim is not None:
            self.film_dec1 = FiLMGenerator(film_z_dim, n_base_channels * 4)
            self.film_dec2 = FiLMGenerator(film_z_dim, n_base_channels * 2)
            self.film_dec3 = FiLMGenerator(film_z_dim, n_base_channels)
            self.film_dec4 = FiLMGenerator(film_z_dim, n_base_channels)
        else:
            self.film_dec1 = None
            self.film_dec2 = None
            self.film_dec3 = None
            self.film_dec4 = None

    def _apply_film(self, x, film_layer, z, store=None, name=None):
        """
        Applies FiLM layer with functionality to store gamma and beta for later analysis
        """
        if film_layer is None or z is None:
            return x
        gamma, beta = film_layer(z)
        if store is not None and name is not None:
            store[name] = {
                'gamma' : gamma.detach().cpu(),
                'beta'  : beta.detach().cpu()
            }
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta  =  beta.unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta

    def forward(self, img, z_film = None, return_film = False):
        c0 = img
        film_vals = {} if return_film else None

        # Encoder
        c1 = self._apply_film(self.conv1(img), self.film_enc1, z_film, film_vals, 'enc1')
        x  = self.down1(c1)
        c2 = self._apply_film(self.conv2(x),   self.film_enc2, z_film, film_vals, 'enc2')
        x  = self.down2(c2)
        c3 = self._apply_film(self.conv3(x),   self.film_enc3, z_film, film_vals, 'enc3')
        x  = self.down3(c3)
        c4 = self._apply_film(self.conv4(x),   self.film_enc4, z_film, film_vals, 'enc4')
        x  = self.down4(c4)

        x = self.bottleneck(x)

        # Decoder
        x = self.up1(x)
        x = self._apply_film(self.conv6(torch.cat([x, c4], 1)), self.film_dec1, z_film, film_vals, 'dec1')
        x = self.up2(x)
        x = self._apply_film(self.conv7(torch.cat([x, c3], 1)), self.film_dec2, z_film, film_vals, 'dec2')
        x = self.up3(x)
        x = self._apply_film(self.conv8(torch.cat([x, c2], 1)), self.film_dec3, z_film, film_vals, 'dec3')
        x = self.up4(x)
        x = self._apply_film(self.conv9(torch.cat([x, c1], 1)), self.film_dec4, z_film, film_vals, 'dec4')
        x = self.final_conv(x)
        
        if self.residual:
            x = torch.add(x, self.convres(c0))
        
        if return_film:
            return x, film_vals
        return x
