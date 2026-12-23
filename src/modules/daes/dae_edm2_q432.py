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
from typing import Union, Literal, Optional

import torch
from numpy import ndarray

from modules.daes.dae import DualDiffusionDAE, DualDiffusionDAEConfig
from modules.mp_tools import LatentStatsTracker, MPConv, mp_silu, mp_sum, normalize, resample_2d, patchify_2d, unpatchify_2d
#from modules.unets.unet_edm2_p6 import UNet, UNetConfig
#from modules.unets.unet_edm2_q432 import UNet, UNetConfig
from utils.resample import FilteredDownsample2D


class MPConvTimeReflect(MPConv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(torch.nn.functional.pad(x, pad=(1,1,0,0), mode="reflect"))

def _crop_edges3(x: torch.Tensor, crop: int) -> torch.Tensor:

    assert x.shape[0] >= 3
    assert x.shape[-1] >= crop * 4

    chk_sz = x.shape[0] // 3

    a = x[:chk_sz, ..., crop*2:]
    b = x[chk_sz:chk_sz*2, ..., :-crop*2]
    c = x[chk_sz*2:, ..., crop:-crop]

    return torch.cat((a,b,c), dim=0)

def residual_space_to_channel_avg(x: torch.Tensor, out_channels: int, factor: int = 2, p_axis: str = "h") -> torch.Tensor:
    in_channels = x.shape[1]
    assert in_channels * factor**2 % out_channels == 0
    assert p_axis in ("h", "w")
    group_size = in_channels * factor**2 // out_channels

    x = torch.nn.functional.pixel_unshuffle(x, factor)
    b, _, h, w = x.shape

    if p_axis == "h":
        return x.view(b, out_channels, group_size, h, w).mean(dim=2)
    else:
        return x.view(b, group_size, out_channels, h, w).mean(dim=1)

def residual_channel_to_space_dup(x: torch.Tensor, out_channels: int, factor: int = 2, p_axis: str = "h") -> torch.Tensor:
    in_channels = x.shape[1]
    assert out_channels * factor**2 % in_channels == 0
    assert p_axis in ("h", "w")
    repeats = out_channels * factor**2 // in_channels

    if p_axis == "h":
        x = x.repeat_interleave(repeats, dim=1)
    else:
        x = x.repeat(1, repeats, 1, 1)

    return torch.nn.functional.pixel_shuffle(x, factor)

@dataclass
class DAE_Config(DualDiffusionDAEConfig):

    in_channels: int     = 9
    in_channels_emb: int = 0
    out_channels: int    = 9
    latent_channels: int = 8
    use_1d_latents: bool = False
    use_latents_pixel_norm: bool = False
    use_normalize_latents: bool = False
    latents_noise_floor: Optional[float] = 0.07
    use_filtered_downsample: bool = False

    in_num_freqs: int = 128
    in_psd_freqs: int = 256

    model_channels: int         = 64        # Base multiplier for the number of channels.
    channel_mult_enc: int       = (1,2,3,4,5)
    channel_mult_dec: list[int] = (1,2,3,4,5)
    channel_mult_emb: int     = 0            # Multiplier for final embedding dimensionality.
    channels_per_head: int    = 64           # Number of channels per attention head.
    num_enc_layers_per_block: int = 3        # Number of resnet blocks per resolution.
    num_dec_layers_per_block: int = 3        # Number of resnet blocks per resolution.
    res_balance: float        = 0.3          # Balance between main branch (0) and residual branch (1).
    attn_balance: float       = 0.3          # Balance between main branch (0) and self-attention (1).
    attn_levels: list[int]    = ()        # List of resolution levels to use self-attention.
    mlp_multiplier: int    = 2               # Multiplier for the number of channels in the MLP.
    mlp_groups: int        = 2               # Number of groups for the MLPs.
    emb_linear_groups: int = 1
    add_pixel_norm: bool   = False

    latents_rescale: Optional[float] = None
    latents_reflect_pad: bool = False

    num_recon_logvars: int = 1

    #unet: Optional[UNetConfig] = None

class Block(torch.nn.Module):

    def __init__(self,
        level: int,                             # Resolution level.
        in_channels: int,                       # Number of input channels.
        out_channels: int,                      # Number of output channels.
        emb_channels: int,                      # Number of embedding channels.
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
        use_attention: bool    = False,    # Use self-attention in this block.
        use_pixel_norm: bool   = False,
        use_filtered_downsample: bool = True,
    ) -> None:
        super().__init__()

        self.level = level
        self.use_attention = use_attention
        self.use_pixel_norm = use_pixel_norm
        self.num_heads = out_channels // channels_per_head
        self.out_channels = out_channels
        self.flavor = flavor
        self.resample_mode = resample_mode
        self.dropout = dropout
        self.res_balance = res_balance / (level + 1) if flavor == "enc" else res_balance
        self.attn_balance = attn_balance
        self.clip_act = clip_act
        self.mlp_groups = mlp_groups

        if resample_mode != "keep" and flavor == "enc" and use_filtered_downsample == True:
            assert resample_mode == "down"
            self.downsample = FilteredDownsample2D(k_size=16, beta=6.95)
        else:
            self.downsample = None

        self.conv_res0 = MPConv(out_channels, out_channels * mlp_multiplier, kernel=(3,3), groups=mlp_groups)
        self.conv_res1 = MPConv(out_channels * mlp_multiplier, out_channels, kernel=(3,3), groups=mlp_groups)

        if in_channels != out_channels:
            self.conv_skip = MPConv(in_channels, out_channels, kernel=(3,3), groups=1)
        else:
            self.conv_skip = None

        if emb_channels > 0:
            self.emb_gain = torch.nn.Parameter(torch.zeros([]))
            self.emb_linear = MPConv(emb_channels, out_channels * mlp_multiplier,
                kernel=(1,1), groups=emb_linear_groups) if emb_channels != 0 else None
        else:
            self.emb_gain = self.emb_linear = None
        
        if self.use_attention == True:
            assert mlp_groups <= self.num_heads and self.num_heads % mlp_groups == 0
            self.attn_q = MPConv(out_channels, out_channels, kernel=(1,1)); self.attn_q.weight.conv_groups = self.num_heads
            self.attn_k = MPConv(out_channels, out_channels, kernel=(1,1)); self.attn_k.weight.conv_groups = self.num_heads
            self.attn_v = MPConv(out_channels, out_channels, kernel=(1,1)); self.attn_v.weight.conv_groups = self.num_heads
            self.attn_proj = MPConv(out_channels, out_channels, kernel=(1,1))

            if emb_channels > 0:
                self.emb_gain_qkv = torch.nn.Parameter(torch.zeros([]))
                self.emb_linear_qkv = MPConv(emb_channels, out_channels, kernel=(1,1))
            else:
                self.emb_gain_qkv = self.emb_linear_qkv = None

    def forward(self, x: torch.Tensor, emb: torch.Tensor, get_target_latents: bool = False) -> torch.Tensor:

        if self.flavor == "enc":
            #if self.resample_mode != "keep":
            #    y = residual_space_to_channel_avg(x, self.out_channels, factor=2)

            if self.conv_skip is not None:
                x = self.conv_skip(x)

            if self.resample_mode == "down":

                if self.downsample is not None:
                    x = self.downsample(x, h=False, w=True)
                else:
                    x = resample_2d(x, "keep_down")
                
                cx = x.shape[2] // (self.level + 1)
                if self.downsample is not None:
                    dx = self.downsample(x[:, :, cx:, :], h=True, w=False)
                else:
                    dx = resample_2d(x[:, :, cx:, :], "down_keep")
                x = torch.cat((x[:, :, :cx, :], dx), dim=2)

            if get_target_latents == True:
                return x
            
            #if self.resample_mode != "keep":
            #    x = mp_sum(x, y, t=0.5)

        if self.flavor == "dec":
            #if self.resample_mode != "keep":
            #    y = residual_channel_to_space_dup(x, self.out_channels, factor=2)

            if self.resample_mode == "up":
                x = resample_2d(x, "keep_up")
                cx = 2 * x.shape[2] // (self.level + 3)
                dx = resample_2d(x[:, :, cx:, :], "up_keep")
                x = torch.cat((x[:, :, :cx, :], dx), dim=2)

            if self.conv_skip is not None:
                x = self.conv_skip(x)

            #if self.resample_mode != "keep":
            #    x = mp_sum(x, y, t=0.5)

        if self.use_pixel_norm == True and self.flavor == "enc":
            x = normalize(x, dim=1)

        y = self.conv_res0(x)

        if self.emb_linear is not None:
            c: torch.Tensor = self.emb_linear(emb, gain=self.emb_gain) + 1.
            y = y * c

        y = mp_silu(normalize(y, dim=1))

        if self.dropout != 0 and self.training == True: # magnitude preserving fix for dropout
            y = torch.nn.functional.dropout(y, p=self.dropout) * (1. - self.dropout)**0.5

        y = self.conv_res1(y)

        x = mp_sum(x, y, t=self.res_balance)
        
        if self.use_attention == True:
            if self.emb_linear_qkv is not None:
                c = self.emb_linear_qkv(emb, gain=self.emb_gain_qkv) + 1.
                y = x * c
            else:
                y = x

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

class DAE(DualDiffusionDAE):

    def __init__(self, config: DAE_Config) -> None:
        super().__init__()
        self.config = config

        block_kwargs = {"mlp_multiplier": config.mlp_multiplier,
                        "mlp_groups": config.mlp_groups,
                        "emb_linear_groups": config.emb_linear_groups,
                        "res_balance": config.res_balance,
                        "attn_balance": config.attn_balance,
                        "channels_per_head": config.channels_per_head,
                        "use_pixel_norm": config.add_pixel_norm,
                        "use_filtered_downsample": config.use_filtered_downsample}
        
        cemb = config.model_channels * config.channel_mult_emb if config.in_channels_emb > 0 else 0

        self.num_levels = len(config.channel_mult_dec)
        self.downsample_ratio = 2 ** (self.num_levels - 1)
        assert config.in_num_freqs % self.downsample_ratio == 0
        self.num_latent_freqs = self.get_num_latent_freqs()

        assert config.in_psd_freqs % config.in_num_freqs == 0
        self.psd_freqs_per_freq = config.in_psd_freqs // config.in_num_freqs
        assert self.psd_freqs_per_freq in (1, 2)

        # embedding
        if config.in_channels_emb > 0:
            self.emb_label = MPConv(config.in_channels_emb, cemb, kernel=())
            self.emb_dim = cemb
        else:
            cemb = 0
            self.emb_label = None
            self.emb_dim = 0

        enc_channels = [config.model_channels * m for m in config.channel_mult_enc]
        dec_channels = [config.model_channels * m for m in config.channel_mult_dec]

        if config.num_recon_logvars > 0:
            self.recon_logvars = torch.nn.Parameter(torch.zeros(config.num_recon_logvars))
        else:
            self.recon_logvars = None
        
        self.latents_stats_tracker = LatentStatsTracker(config.latent_channels)

        self.latents_downsample_levels = max(len(dec_channels) - len(enc_channels), 0)
        if self.latents_downsample_levels > 0 and config.use_filtered_downsample == True:
            assert config.use_1d_latents == False
            self.latents_downsample = FilteredDownsample2D(k_size=30, beta=6.95)
        else:
            self.latents_downsample = None

        # encoder
        self.enc = torch.nn.ModuleDict()
        cin = config.in_channels
        
        for level in range(len(enc_channels)):
            
            cout = enc_channels[level]

            if level == 0:
                if self.psd_freqs_per_freq == 2:
                    self.enc[f"conv_in"] = MPConv(config.in_channels, cout, kernel=(6,3), stride=(2,1), padding=(2,1), bias=True)
                else:
                    self.enc[f"conv_in"] = MPConv(config.in_channels, cout, kernel=(3,3), bias=True)
            else:
                self.enc[f"block{level}_down"] = Block(level, cin, cout, cemb,
                    use_attention=level in config.attn_levels, flavor="enc", resample_mode="down", **block_kwargs)
            
            for idx in range(config.num_enc_layers_per_block):
                cin = cout
                cout = enc_channels[level]
                self.enc[f"block{level}_layer{idx}"] = Block(level, cout, cout, cemb,
                    use_attention=level in config.attn_levels, flavor="enc", **block_kwargs)

            cin = cout

        if config.use_1d_latents == True:
            self.conv_latents_out = MPConv(enc_channels[-1] * self.num_latent_freqs, config.latent_channels, kernel=(1,1))
            self.conv_latents_in = MPConv(config.latent_channels, dec_channels[-1] * self.num_latent_freqs, kernel=(1,1))
            with torch.no_grad():
                self.conv_latents_in.weight.copy_(torch.linalg.pinv(self.conv_latents_out.weight.data[:, :, 0, 0])[:, :, None, None])
        else:
            latents_conv_cls = MPConv if config.latents_reflect_pad == False else MPConvTimeReflect
            latents_conv_padding = (1,0) if config.latents_reflect_pad == True else None

            self.conv_latents_out: MPConv = latents_conv_cls(enc_channels[-1], config.latent_channels, kernel=(3,3), padding=latents_conv_padding)
            self.conv_latents_in: MPConv = latents_conv_cls(config.latent_channels, dec_channels[-1], kernel=(3,3), bias=True, padding=latents_conv_padding)

        if config.use_normalize_latents == False:
            self.latents_out_gain = torch.nn.Parameter(torch.ones([]))
        else:
            self.latents_out_gain = None

        # decoder
        self.dec = torch.nn.ModuleDict()
        cin = dec_channels[-1]

        for level in reversed(range(0, self.num_levels)):
            
            cout = dec_channels[level]

            if level == self.num_levels - 1:
                self.dec[f"block{level}_in0"] = Block(level, cin, cout, cemb,
                    use_attention=level in config.attn_levels, flavor="dec", **block_kwargs)
            else:
                self.dec[f"block{level}_up"] = Block(level, cin, cout, cemb,
                    use_attention=level in config.attn_levels, flavor="dec", resample_mode="up", **block_kwargs)
            
            for idx in range(config.num_dec_layers_per_block):
                cin = cout
                cout = dec_channels[level]
                self.dec[f"block{level}_layer{idx}"] = Block(level, cout, cout, cemb,
                    use_attention=level in config.attn_levels, flavor="dec", **block_kwargs)

        if self.psd_freqs_per_freq == 2:
            self.conv_out = MPConv(cout, self.config.out_channels, kernel=(7,3))
        else:
            self.conv_out = MPConv(cout, self.config.out_channels, kernel=(3,3))

        self.out_gain = torch.nn.Parameter(torch.ones([]))
        
        #if config.unet is not None:
        #    self.unet = UNet(config.unet)
        #else:
        #    self.unet = None

    def get_num_latent_freqs(self) -> int:

        num_downsamples = self.num_levels - 1
        height = self.config.in_num_freqs

        for i in range(1, num_downsamples + 1):
            retained = height // (i + 1)
            remaining = height - retained
            height = retained + remaining // 2
        
        return height

    def get_embeddings(self, emb_in: torch.Tensor) -> torch.Tensor:
        if self.emb_label is not None:
            return mp_silu(self.emb_label(normalize(emb_in).to(device=self.device, dtype=self.dtype)))
        else:
            return None
    
    def get_recon_loss_logvar(self) -> torch.Tensor:
        return getattr(self, "recon_logvars", None)
    
    def get_latent_shape(self, mel_spec_shape: Union[torch.Size, tuple[int, int, int, int]]) -> torch.Size:
        if len(mel_spec_shape) == 4:
            if self.config.use_1d_latents == True:
                return (mel_spec_shape[0], self.config.latent_channels, 1,
                        mel_spec_shape[3] // 2 ** (self.num_levels-1))
            else:
                return (mel_spec_shape[0], self.config.latent_channels,
                        self.num_latent_freqs,
                        mel_spec_shape[3] // 2 ** (self.num_levels-1))
        else:
            raise ValueError(f"Invalid sample shape: {mel_spec_shape}")
        
    def get_mel_spec_shape(self, latent_shape: Union[torch.Size, tuple[int, int, int, int]]) -> torch.Size:
        if len(latent_shape) == 4:
            return (latent_shape[0], self.config.out_channels,
                self.config.in_psd_freqs, latent_shape[3] * 2 ** (self.num_levels-1))
        else:
            raise ValueError(f"Invalid latent shape: {latent_shape}")
        
    def encode(self, x: torch.Tensor, embeddings: torch.Tensor, training: bool = False) -> torch.Tensor:

        if embeddings is not None:
            embeddings = embeddings[:, :, None, None]

        x = x.to(dtype=torch.bfloat16)

        for name, block in self.enc.items():
            if "conv" in name:
                x = block(x)
            else:
                x = block(x, embeddings)
        
        if self.config.use_1d_latents == True:
            assert x.shape[2] == self.num_latent_freqs
            x = patchify_2d(x, self.num_latent_freqs, 1)

        latents: torch.Tensor = self.conv_latents_out(x)

        if self.latents_downsample_levels > 0:

            for i in range(self.latents_downsample_levels):
                level = i + len(self.config.channel_mult_enc)

                if self.latents_downsample is not None:
                    latents = self.latents_downsample(latents, h=False, w=True)
                else:
                    latents = resample_2d(latents, "keep_down")
                
                cx = latents.shape[2] // (level + 1)
                if self.latents_downsample is not None:
                    dx = self.latents_downsample(latents[:, :, cx:, :], h=True, w=False)
                else:
                    dx = resample_2d(latents[:, :, cx:, :], "down_keep")
                latents = torch.cat((latents[:, :, :cx, :], dx), dim=2)

        latents = latents.float()

        if self.config.use_normalize_latents == True:
            latents = normalize(latents, dim=1 if self.config.use_latents_pixel_norm == True else None)
        else:
            latents = latents * self.latents_out_gain
            
        if training == False:
            assert self.training == False
            #latents = self.latents_stats_tracker.remove_mean(latents, mode="per_channel")
            #latents = self.latents_stats_tracker.unscale(latents, mode="per_channel")
            
            if self.config.latents_rescale is not None:
                latents = latents / self.config.latents_rescale

        return latents

    def decode(self, x: torch.Tensor, embeddings: torch.Tensor, training: bool = False) -> torch.Tensor:

        x = x.float()
        
        if training == False:
            assert self.training == False
            
            if self.config.latents_rescale is not None:
                x = x * self.config.latents_rescale

            #x = self.latents_stats_tracker.rescale(x, mode="per_channel")
            #x = self.latents_stats_tracker.add_mean(x, mode="per_channel")
            
            if self.config.use_normalize_latents == True:
                x = normalize(x.float(), dim=1 if self.config.use_latents_pixel_norm == True else None)

        if self.config.latents_noise_floor is not None:
            x = x + torch.randn_like(x) * self.config.latents_noise_floor

        x = self.conv_latents_in(x.to(dtype=torch.bfloat16))

        if self.config.use_1d_latents == True:
            assert x.shape[2] == 1
            x = unpatchify_2d(x, self.num_latent_freqs, 1)

        if embeddings is not None:
            embeddings = embeddings[:, :, None, None]

        for block in self.dec.values():
            x = block(x, embeddings)

        if self.psd_freqs_per_freq == 2:
            x = resample_2d(x, "up_keep")

        x: torch.Tensor = self.conv_out(x, gain=self.out_gain)

        return x

    def get_target_latents(self, x: torch.Tensor) -> torch.Tensor:

        x = x.to(dtype=torch.bfloat16)

        for name, block in self.enc.items():
            if "conv" in name:
                x = block(x)
            else:
                x = block(x, None, get_target_latents=True)
        
        if self.config.use_1d_latents == True:
            assert False

        latents: torch.Tensor = self.conv_latents_out(x)

        if self.latents_downsample_levels > 0:

            for i in range(self.latents_downsample_levels):
                level = i + len(self.config.channel_mult_enc)

                if self.latents_downsample is not None:
                    latents = self.latents_downsample(latents, h=False, w=True)
                else:
                    latents = resample_2d(latents, "keep_down")
                
                cx = latents.shape[2] // (level + 1)
                if self.latents_downsample is not None:
                    dx = self.latents_downsample(latents[:, :, cx:, :], h=True, w=False)
                else:
                    dx = resample_2d(latents[:, :, cx:, :], "down_keep")
                latents = torch.cat((latents[:, :, :cx, :], dx), dim=2)

        latents = latents.float()

        latents = latents - latents.mean(dim=(0,2,3), keepdim=True)
        latents = latents / (latents.std(dim=(0,2,3), keepdim=True) + 1e-10)

        return latents
        
    def forward(self, samples: torch.Tensor, audio_embeddings: torch.Tensor, edge_crop: int = 0, return_target_latents_loss: bool = False) -> tuple[torch.Tensor, ...]:
        
        dae_embeddings = self.get_embeddings(audio_embeddings)
        latents = self.encode(samples, dae_embeddings, training=True)

        if return_target_latents_loss == True:
            target_latents = self.get_target_latents(samples)

            #target_latents = target_latents.lerp(target_latents.detach(), 0.5)
            target_latents_loss = torch.nn.functional.mse_loss(latents, target_latents, reduction="none").mean(dim=(1,2,3))

        if edge_crop > 0:
            assert edge_crop % self.downsample_ratio == 0
            latents = _crop_edges3(latents, edge_crop // self.downsample_ratio)

        """
        if batch_sigma is not None:
            
            assert self.unet is not None

            #unet_input_latents = self.latents_stats_tracker.remove_mean(latents, mode="per_channel")
            #unet_input_latents = self.latents_stats_tracker.unscale(unet_input_latents, mode="per_channel")
            unet_input_latents = latents

            conditioning_mask = torch.ones(unet_input_latents.shape[0], device=unet_input_latents.device)

            noise = torch.randn(unet_input_latents.shape, device=unet_input_latents.device, dtype=torch.float32)
            noise = (noise * batch_sigma.view(-1, 1, 1, 1)).detach()

            denoised, error_logvar = self.unet(unet_input_latents + noise, batch_sigma, None, audio_embeddings, conditioning_mask=conditioning_mask)
            
            #batch_loss_weight = (batch_sigma**2 + 1) / batch_sigma**2
            batch_loss_weight = 2 * 2**0.5 / batch_sigma**2
            #batch_weighted_loss = torch.nn.functional.mse_loss(denoised, latents, reduction="none").mean(dim=(1,2,3)) * batch_loss_weight
            error = denoised - latents
            error = error - error.mean(dim=3, keepdim=True).detach()
            #error = error / (error.std(dim=3, keepdim=True) + 1e-3).detach()
            batch_weighted_loss = error.pow(2).mean(dim=(1,2,3)) * batch_loss_weight

            error_logvar = error_logvar.mean()
            batch_loss = batch_weighted_loss / error_logvar.exp() + error_logvar
            #bucket_log_loss = batch_weighted_loss
            bucket_log_loss = (0.5 / 2**0.5 * batch_weighted_loss * batch_sigma**2) * (batch_sigma**2 + 1) / batch_sigma**2
            decode_latents = latents
        else:
            assert self.unet is None
            batch_loss = bucket_log_loss = None
        """

        ddec_cond = self.decode(latents, dae_embeddings, training=True)

        if return_target_latents_loss == True:
            return latents, ddec_cond, self.get_recon_loss_logvar(), target_latents_loss
        else:
            return latents, ddec_cond, self.get_recon_loss_logvar()

    def latents_to_img(self, latents: torch.Tensor, **kwargs) -> ndarray:
        
        if self.config.use_1d_latents == True:

            latents = latents.reshape(latents.shape[0], latents.shape[1] // 4, 4, latents.shape[3])
            latents = latents.permute(0, 2, 1, 3).contiguous()
            
            return super().latents_to_img(latents, img_split_stereo=False, **kwargs)
        else:

            if self.config.latent_channels > 8:
                latents = unpatchify_2d(latents, latents.shape[1]//8, 1)            

            return super().latents_to_img(latents, img_split_stereo=False, **kwargs)

    def tiled_encode(self, x: torch.Tensor, embeddings: torch.Tensor, max_chunk: int = 6144, overlap: int = 256) -> torch.Tensor:

        raise NotImplementedError()
    
        x_w = x.shape[-1]
        ds = self.downsample_ratio
        
        assert max_chunk % ds == 0, "max_chunk must be divisible by downsample ratio"
        assert overlap % ds == 0, "overlap must be divisible by downsample ratio"
        assert x_w % ds == 0, "sample length must be divisible by downsample ratio"

        if x_w <= max_chunk:
            return self.encode(x, embeddings)
        
        min_chunk_len = overlap * 3
        out_overlap = overlap // ds
        
        latents_shape = (x.shape[0], self.config.latent_channels*2, x.shape[-2] // ds, x.shape[-1] // ds)
        latents = torch.zeros(latents_shape, device=x.device, dtype=x.dtype)
        
        # encode latents in overlapping chunks
        for w_start in range(0, x_w, max_chunk - overlap*2):

            if w_start >= x_w:
                break
                
            # sample boundaries including overlap
            chunk_start = max(0, w_start)
            chunk_end = min(x_w, w_start + max_chunk)
            
            # if last chunk is too small, extend it to the left
            if chunk_end - chunk_start < min_chunk_len:
                chunk_start -= min_chunk_len - (chunk_end - chunk_start)

            chunk = x[:, :, :, chunk_start:chunk_end]
            latents_chunk = self.encode(chunk, embeddings, normalize_latents=False)
            
            # latent boundaries including overlap
            out_start = chunk_start // ds
            out_end = chunk_end // ds
            
            # first chunk: keep left edge, other chunks: discard left overlap
            is_first_chunk = (w_start == 0)
            valid_start = 0 if is_first_chunk else out_overlap
            
            # last chunk: keep right edge, other chunks: discard right overlap
            is_last_chunk = (chunk_end == x_w)
            valid_end = latents_chunk.shape[3] if is_last_chunk else latents_chunk.shape[3] - out_overlap
            
            # latent boundaries excluding overlap
            dest_start = out_start if is_first_chunk else out_start + out_overlap
            dest_end = out_end if is_last_chunk else out_end - out_overlap
            
            latents[:, :, :, dest_start:dest_end] = latents_chunk[:, :, :, valid_start:valid_end]
        
        return latents