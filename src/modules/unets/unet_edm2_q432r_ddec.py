# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Improved diffusion model architecture proposed in the paper
"Analyzing and Improving the Training Dynamics of Diffusion Models"."""

# Modifications under MIT License
#
# Copyright (c) 2023 Christopher Friesen
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from dataclasses import dataclass
from typing import Union, Optional, Literal, Callable

import torch

from modules.unets.unet import DualDiffusionUNet, DualDiffusionUNetConfig
from modules.mp_tools import MPFourier, MPConv, mp_cat, mp_silu, mp_sum, normalize, resample_2d, patchify_2d
from modules.formats.format import DualDiffusionFormat


@dataclass
class UNetConfig(DualDiffusionUNetConfig):

    in_channels:  int = 2
    out_channels: int = 2
    in_channels_emb: int = 0
    in_channels_x_ref: int = 9

    x_ref_sigma_scale: float = 0
    x_ref_noise_mel_density_pow: float = 0
    
    in_num_freqs: int = 128
    in_psd_freqs: int = 256

    model_channels: int  = 64                # Base multiplier for the number of channels.
    logvar_channels: int = 192               # Number of channels for training uncertainty estimation.
    channel_mult: list[int]    = (1,2,3,4)   # Per-resolution multipliers for the number of channels.
    double_midblock: bool      = False
    midblock_attn: bool        = False
    channel_mult_noise: Optional[int] = 4    # Multiplier for noise embedding dimensionality.
    channel_mult_emb: Optional[int]   = 4    # Multiplier for final embedding dimensionality.
    channels_per_head: int    = 64           # Number of channels per attention head.
    num_layers_per_block: int = 3            # Number of resnet blocks per resolution.
    label_balance: float      = 0.5          # Balance between noise embedding (0) and class embedding (1).
    concat_balance: float     = 0.5          # Balance between skip connections (0) and main path (1).
    res_balance: float        = 0.3          # Balance between main branch (0) and residual branch (1).
    attn_balance: float       = 0.3          # Balance between main branch (0) and self-attention (1).
    attn_levels: list[int]    = ()           # List of resolution levels to use self-attention.
    mlp_multiplier: int    = 2               # Multiplier for the number of channels in the MLP.
    mlp_groups: int        = 1               # Number of groups for the MLPs.
    emb_linear_groups: int = 1

class Block(torch.nn.Module):

    def __init__(self,
        level: int,                             # Resolution level.
        in_channels: int,                       # Number of input channels.
        out_channels: int,                      # Number of output channels.
        emb_channels: int,                      # Number of embedding channels.
        num_freqs: int,         
        flavor: Literal["enc", "dec"] = "enc",
        resample_mode: Literal["keep", "up", "down"] = "keep",
        dropout: float         = 0.,       # Dropout probability.
        res_balance: float     = 0.3,      # Balance between main branch (0) and residual branch (1).
        attn_balance: float    = 0.3,      # Balance between main branch (0) and self-attention (1).
        clip_act: float        = 256,      # Clip output activations. None = do not clip.
        mlp_multiplier: int    = 1,        # Multiplier for the number of channels in the MLP.
        mlp_groups: int        = 1,        # Number of groups for the MLP.
        emb_linear_groups: int = 1,
        channels_per_head: int = 64,       # Number of channels per attention head.
        use_attention: bool    = False     # Use self-attention in this block.
    ) -> None:
        super().__init__()

        self.level = level
        self.num_freqs = num_freqs
        self.use_attention = use_attention
        self.num_heads = out_channels // channels_per_head
        self.out_channels = out_channels
        self.flavor = flavor
        self.resample_mode = resample_mode
        self.dropout = dropout
        self.res_balance = res_balance
        self.attn_balance = attn_balance
        self.clip_act = clip_act
        
        self.conv_res0 = MPConv(out_channels if flavor == "enc" else in_channels,
                                out_channels * mlp_multiplier, kernel=(3,3), groups=mlp_groups)
        self.conv_res1 = MPConv(out_channels * mlp_multiplier, out_channels, kernel=(3,3), groups=mlp_groups)

        if in_channels != out_channels:
            self.conv_skip = MPConv(in_channels, out_channels, kernel=(3,3), groups=1)
        else:
            self.conv_skip = None

        self.emb_gain = torch.nn.Parameter(torch.zeros([]))
        self.emb_linear = MPConv(emb_channels, out_channels * mlp_multiplier,
            kernel=(1,1), groups=emb_linear_groups) if emb_channels != 0 else None
        
        if self.use_attention:
            assert mlp_groups <= self.num_heads and self.num_heads % mlp_groups == 0
            self.attn_q = MPConv(out_channels, out_channels, kernel=(1,1)); self.attn_q.weight.conv_groups = self.num_heads
            self.attn_k = MPConv(out_channels, out_channels, kernel=(1,1)); self.attn_k.weight.conv_groups = self.num_heads
            self.attn_v = MPConv(out_channels, out_channels, kernel=(1,1)); self.attn_v.weight.conv_groups = self.num_heads
            self.attn_proj = MPConv(out_channels, out_channels, kernel=(1,1))

            self.emb_gain_qkv = torch.nn.Parameter(torch.zeros([]))
            self.emb_linear_qkv = MPConv(emb_channels, out_channels, kernel=(1,1))

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        
        #if self.flavor == "enc":
        #    if self.conv_skip is not None:
        #        x = self.conv_skip(x)

        #x = resample_2d(x, mode=self.resample_mode)

        if self.flavor == "enc":

            if self.conv_skip is not None:
                x = self.conv_skip(x)

            if self.resample_mode == "down":

                x = resample_2d(x, "keep_down")
                
                cx = x.shape[2] // (self.level + 1)
                dx = resample_2d(x[:, :, cx:, :], "down_keep")
                x = torch.cat((x[:, :, :cx, :], dx), dim=2)

        if self.flavor == "dec":

            if self.resample_mode == "up":
                x = resample_2d(x, "keep_up")
                cx = 2 * x.shape[2] // (self.level + 3)
                dx = resample_2d(x[:, :, cx:, :], "up_keep")
                x = torch.cat((x[:, :, :cx, :], dx), dim=2)

            #if self.conv_skip is not None:
            #    x = self.conv_skip(x)

        if self.flavor == "enc":
            x = normalize(x, dim=1) # pixel norm

        y = self.conv_res0(mp_silu(x))

        c = self.emb_linear(emb, gain=self.emb_gain) + 1.
        y = mp_silu(y * c)

        if self.dropout != 0 and self.training == True: # magnitude preserving fix for dropout
            y = torch.nn.functional.dropout(y, p=self.dropout) * (1. - self.dropout)**0.5

        y = self.conv_res1(y)

        if self.flavor == "dec" and self.conv_skip is not None:
            x = self.conv_skip(x)
        x = mp_sum(x, y, t=self.res_balance)
        
        if self.use_attention:
            c = self.emb_linear_qkv(emb, gain=self.emb_gain_qkv) + 1.
            y = x * c

            # bizarrely this is way faster than doing a single qkv projection, and uses less memory (with compile)
            q: torch.Tensor = self.attn_q(y)
            k: torch.Tensor = self.attn_k(y)
            v: torch.Tensor = self.attn_v(y)
            q = q.reshape(q.shape[0], self.num_heads, -1, y.shape[2] * y.shape[3])
            k = k.reshape(k.shape[0], self.num_heads, -1, y.shape[2] * y.shape[3])
            v = v.reshape(v.shape[0], self.num_heads, -1, y.shape[2] * y.shape[3])
            q = normalize(q, dim=2).transpose(-1, -2)
            k = normalize(k, dim=2).transpose(-1, -2)
            v = normalize(v, dim=2).transpose(-1, -2)

            y = torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(-1, -2)

            y = self.attn_proj(y.reshape(*x.shape))
            x = mp_sum(x, y, t=self.attn_balance)

        if self.clip_act is not None:
            x = x.clip_(-self.clip_act, self.clip_act)

        return x

class UNet(DualDiffusionUNet):

    def __init__(self, config: UNetConfig) -> None:
        super().__init__()
        self.config = config

        block_kwargs = {"dropout": config.dropout,
                        "mlp_multiplier": config.mlp_multiplier,
                        "mlp_groups": config.mlp_groups,
                        "emb_linear_groups": config.emb_linear_groups,
                        "res_balance": config.res_balance,
                        "attn_balance": config.attn_balance,
                        "channels_per_head": config.channels_per_head}

        assert config.x_ref_noise_mel_density_pow <= 0
        cblock = [config.model_channels * x for x in config.channel_mult]
        cnoise = config.model_channels * config.channel_mult_noise if config.channel_mult_noise is not None else max(cblock)
        cemb = config.model_channels * config.channel_mult_emb if config.channel_mult_emb is not None else max(cblock)

        self.num_levels = len(config.channel_mult)

        assert config.in_psd_freqs % config.in_num_freqs == 0
        self.psd_freqs_per_freq = config.in_psd_freqs // config.in_num_freqs
        assert self.psd_freqs_per_freq >= 1
        
        # Embedding.
        self.emb_fourier = MPFourier(cnoise)
        self.emb_noise = MPConv(cnoise, cemb, kernel=())
        self.emb_label = MPConv(config.in_channels_emb, cemb, kernel=()) if config.in_channels_emb > 0 else None

        # Training uncertainty estimation.
        self.logvar_fourier = MPFourier(config.logvar_channels)
        self.logvar_linear = MPConv(config.logvar_channels, 1, kernel=(), disable_weight_norm=True)
        self.logvar_linear.weight.data.fill_(0)

        # Encoder.
        if self.psd_freqs_per_freq == 1:
            self.conv_x_ref_in = MPConv(config.in_channels_x_ref, cblock[0], kernel=(3,3))
        elif self.psd_freqs_per_freq == 2:
            self.conv_x_ref_in = MPConv(config.in_channels_x_ref, cblock[0], kernel=(6,3), stride=(2,1), padding=(2,1))
        else:
            self.conv_x_ref_in = MPConv(config.in_channels_x_ref * self.psd_freqs_per_freq, cblock[0], kernel=(1,3))

        self.x_ref_balance = torch.nn.Parameter(torch.zeros([]))

        self.enc = torch.nn.ModuleDict()
        cin = config.in_channels

        for level, channels in enumerate(cblock):
            
            num_freqs = config.in_num_freqs // 2**level
            cout = channels

            if level == 0:
                self.enc[f"conv_in"] = MPConv(cin, cout, kernel=(3,3), bias=True)
            else:
                self.enc[f"block{level}_down"] = Block(level, cin, cout, cemb, num_freqs,
                    use_attention=level in config.attn_levels, flavor="enc", resample_mode="down", **block_kwargs)
            
            for idx in range(config.num_layers_per_block):
                cin = cout
                cout = channels
                self.enc[f"block{level}_layer{idx}"] = Block(level, cin, cout, cemb, num_freqs,
                    use_attention=level in config.attn_levels, flavor="enc", **block_kwargs)

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        skips = [block.out_channels for block in self.enc.values()]
        
        for level, channels in reversed(list(enumerate(cblock))):
            
            num_freqs = config.in_num_freqs // 2**level

            if level == len(cblock) - 1:
                self.dec[f"block{level}_in0"] = Block(level, cout, cout, cemb, num_freqs,
                    use_attention=config.midblock_attn, flavor="dec", **block_kwargs)
                if config.double_midblock == True:
                    self.dec[f"block{level}_in1"] = Block(level, cout, cout, cemb, num_freqs,
                        use_attention=config.midblock_attn, flavor="dec", **block_kwargs)
            else:
                self.dec[f"block{level}_up"] = Block(level, cout, cout, cemb, num_freqs,
                    use_attention=level in config.attn_levels, flavor="dec", resample_mode="up", **block_kwargs)

            for idx in range(config.num_layers_per_block + 1):
                cin = cout + skips.pop()
                cout = channels
                self.dec[f"block{level}_layer{idx}"] = Block(level, cin, cout, cemb, num_freqs,
                    use_attention=level in config.attn_levels, flavor="dec", **block_kwargs)
                
        self.out_gain = torch.nn.Parameter(torch.zeros([]))
        self.conv_out = MPConv(cout, config.out_channels, kernel=(3,3))

    def get_embeddings(self, emb_in: torch.Tensor, conditioning_mask: torch.Tensor) -> torch.Tensor:
        if self.config.in_channels_emb > 0:
            c_embedding = self.emb_label(normalize(emb_in).to(device=self.device, dtype=self.dtype))
            u_embedding = torch.zeros_like(c_embedding)
            return mp_sum(u_embedding, c_embedding, t=conditioning_mask.unsqueeze(1).to(u_embedding.dtype))
        else:
            return None
        
    def get_sigma_loss_logvar(self, sigma: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.logvar_linear(self.logvar_fourier(sigma.flatten().log() / 4)).view(-1, 1, 1, 1).float()
    
    def get_latent_shape(self, latent_shape: Union[torch.Size, tuple[int, int, int, int]]) -> torch.Size:
        return latent_shape[0:2] + ((latent_shape[2] // 2**(self.num_levels-1)) * 2**(self.num_levels-1),
                                    (latent_shape[3] // 2**(self.num_levels-1)) * 2**(self.num_levels-1))

    def forward(self, x_in: torch.Tensor,
                sigma: torch.Tensor,
                format: DualDiffusionFormat,
                embeddings: torch.Tensor,
                x_ref: Optional[torch.Tensor] = None,
                perturbed_input: Optional[torch.Tensor] = None,
                conditioning_mask: Optional[torch.Tensor] = None,
                align_loss_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
                ) -> tuple[torch.Tensor, ...]:

        with torch.no_grad():
            sigma = sigma.view(-1, 1, 1, 1).float()
            
            # Preconditioning weights.
            c_skip = self.config.sigma_data ** 2 / (sigma ** 2 + self.config.sigma_data ** 2)
            c_out = sigma * self.config.sigma_data / (sigma ** 2 + self.config.sigma_data ** 2).sqrt()
            c_in = 1 / (self.config.sigma_data ** 2 + sigma ** 2).sqrt()
            c_noise = (sigma.flatten().log() / 4).to(self.dtype)

            if perturbed_input is not None:
                x = (c_in * perturbed_input).to(dtype=torch.bfloat16)
            else:
                x = (c_in * x_in).to(dtype=torch.bfloat16)

            emb = self.emb_fourier(c_noise)
        
        # embedding
        if self.config.in_channels_emb > 0:
            if conditioning_mask is not None: # nuisance due to ddp wrapper limitations
                assert self.training == True
                embeddings = self.get_embeddings(embeddings, conditioning_mask)
            else:
                assert self.training == False

        emb = self.emb_noise(emb)
        if self.config.in_channels_emb > 0:
            emb = mp_sum(emb, embeddings, t=self.config.label_balance)
        emb = mp_silu(emb[:, :, None, None]).to(dtype=torch.bfloat16)

        align_loss: list[torch.Tensor] = [] if align_loss_fn is not None else None

        if x_ref.shape[1] == self.config.in_channels_x_ref * 2:
            if self.config.x_ref_noise_mel_density_pow != 0:
                mel_density = format.get_mel_density(x_ref.shape[-2], pow=self.config.x_ref_noise_mel_density_pow, normalize=True).float()
            else:
                mel_density = 1

            x_ref, x_ref_noise = x_ref.float().chunk(2, dim=1)

            x_ref_sigma = self.config.x_ref_sigma_scale * mel_density
            x_ref = (x_ref + x_ref_noise * x_ref_sigma) / (x_ref_sigma**2 + 1) ** 0.5
        
        if self.psd_freqs_per_freq > 2:
            x_ref = patchify_2d(x_ref, self.psd_freqs_per_freq, 1)
        x_ref = self.conv_x_ref_in(x_ref.to(dtype=torch.bfloat16))

        #if align_loss is not None:
        #    align_loss.append(align_loss_fn(x_ref))
            
        # encoder
        skips = []
        for name, block in self.enc.items():
            if "conv" in name:
                x = block(x)
                
                if self.config.in_channels_x_ref > 0:
                    x = mp_sum(x, x_ref, t=self.x_ref_balance.sigmoid())
            else:
                x = block(x, emb)
            skips.append(x)

            if align_loss is not None:
                align_loss.append(align_loss_fn(x))

        # decoder
        for name, block in self.dec.items():
            if "layer" in name:
                x = mp_cat(x, skips.pop(), t=self.config.concat_balance)
            x = block(x, emb)

            if align_loss is not None:
                align_loss.append(align_loss_fn(x))

        x: torch.Tensor = self.conv_out(x, gain=self.out_gain)
        if align_loss is not None:
            align_loss.append(align_loss_fn(x))

        D_x: torch.Tensor = c_skip * x_in.float() + c_out * x.float()
        #if align_loss is not None:
        #    align_loss.append(align_loss_fn(D_x))

        if align_loss is None:
            return D_x, self.get_sigma_loss_logvar(sigma)
        else:
            #align_loss.append(align_loss.pop(0))
            return D_x, self.get_sigma_loss_logvar(sigma), align_loss
