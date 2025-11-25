"""
Efficient U-Net Model for DDPM
Optimized for 28x28 MNIST images with reduced parameters for faster training.
"""

import torch
import torch.nn as nn
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for timestep encoding."""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time embedding."""
    
    def __init__(self, in_channels, out_channels, time_emb_dim, dropout=0.1):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()
    
    def forward(self, x, time_emb):
        h = self.block1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        
        h = self.block2(h)
        
        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """Self-attention block for U-Net."""
    
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
    
    def forward(self, x):
        batch, channels, height, width = x.shape
        residual = x
        
        x = self.norm(x)
        qkv = self.qkv(x)
        
        # Reshape for multi-head attention
        qkv = qkv.reshape(batch, 3, self.num_heads, channels // self.num_heads, height * width)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # (3, batch, heads, H*W, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        scale = (channels // self.num_heads) ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
        
        # Apply attention to values
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).reshape(batch, channels, height, width)
        out = self.proj(out)
        
        return out + residual


class Downsample(nn.Module):
    """Downsampling layer."""
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
    
    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Upsampling layer."""
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
    
    def forward(self, x):
        x = nn.functional.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class UNet(nn.Module):
    """
    Efficient U-Net for MNIST DDPM.
    Optimized for 28x28 images with reduced parameters.
    """
    
    def __init__(
        self,
        in_channels=1,
        base_channels=64,
        channel_mults=(1, 2, 2),
        num_res_blocks=2,
        time_emb_dim=256,
        dropout=0.1,
        attention_resolutions=(14,)
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.num_res_blocks = num_res_blocks
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim)
        )
        
        # Initial convolution - can handle variable input channels
        self.init_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        
        # Downsampling
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        
        channels = [base_channels]
        now_channels = base_channels
        
        for i, mult in enumerate(channel_mults):
            out_channels = base_channels * mult

            for _ in range(num_res_blocks):
                self.down_blocks.append(
                    ResidualBlock(now_channels, out_channels, time_emb_dim, dropout)
                )
                now_channels = out_channels
                channels.append(now_channels)

                # Add attention at specified resolutions
                if 28 // (2 ** i) in attention_resolutions:
                    self.down_blocks.append(AttentionBlock(now_channels))
                    channels.append(now_channels)

            # Downsample (except for last level)
            if i != len(channel_mults) - 1:
                self.down_samples.append(Downsample(now_channels))
                channels.append(now_channels)  # Add downsampled channels for skip connections
            else:
                self.down_samples.append(nn.Identity())
        
        # Middle
        self.mid_block1 = ResidualBlock(now_channels, now_channels, time_emb_dim, dropout)
        self.mid_attn = AttentionBlock(now_channels)
        self.mid_block2 = ResidualBlock(now_channels, now_channels, time_emb_dim, dropout)
        
        # Upsampling
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        
        for i, mult in enumerate(reversed(channel_mults)):
            out_channels = base_channels * mult
            
            for j in range(num_res_blocks + 1):
                self.up_blocks.append(
                    ResidualBlock(
                        now_channels + channels.pop(),
                        out_channels,
                        time_emb_dim,
                        dropout
                    )
                )
                now_channels = out_channels
                
                # Add attention at specified resolutions
                if 28 // (2 ** (len(channel_mults) - 1 - i)) in attention_resolutions:
                    self.up_blocks.append(AttentionBlock(now_channels))
            
            # Upsample (except for first level)
            if i != len(channel_mults) - 1:
                self.up_samples.append(Upsample(now_channels))
            else:
                self.up_samples.append(nn.Identity())
        
        # Final output
        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, now_channels),
            nn.SiLU(),
            nn.Conv2d(now_channels, in_channels, kernel_size=3, padding=1)
        )
    
    def forward(self, x, timesteps):
        # Handle RGB input during generation
        original_channels = x.shape[1]

        if original_channels == 3 and self.in_channels == 1:
            # Convert RGB input to grayscale for processing with trained model
            # This allows starting from RGB noise but getting single digit results
            x_gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

            # Process the grayscale image with the trained model
            # Time embedding
            time_emb = self.time_mlp(timesteps)

            # Initial convolution
            h = self.init_conv(x_gray)

            # Rest of the U-Net forward pass...
            hs = [h]

            # Downsampling
            idx = 0
            for i in range(len(self.channel_mults)):
                for _ in range(self.num_res_blocks):
                    h = self.down_blocks[idx](h, time_emb)
                    hs.append(h)
                    idx += 1

                if i != len(self.channel_mults) - 1:
                    h = self.down_samples[i](h)
                    hs.append(h)

            # Middle
            h = self.mid_block1(h, time_emb)
            h = self.mid_attn(h)
            h = self.mid_block2(h, time_emb)

            # Upsampling
            idx = 0
            for i in range(len(self.channel_mults)):
                for j in range(self.num_res_blocks + 1):
                    if len(hs) > 0:
                        h = torch.cat([h, hs.pop()], dim=1)
                        h = self.up_blocks[idx](h, time_emb)
                        idx += 1

                if i != len(self.channel_mults) - 1:
                    h = self.up_samples[i](h)

            # Output
            h = self.out_conv(h)

            # Copy the grayscale result to all three RGB channels
            return h.repeat(1, 3, 1, 1)  # [B, 1, H, W] -> [B, 3, H, W]

        else:
            # Standard forward pass for training (1 channel)
            # Time embedding
            time_emb = self.time_mlp(timesteps)

            # Initial convolution
            h = self.init_conv(x)

        # Store skip connections
        hs = [h]

        # Downsampling
        idx = 0
        for i in range(len(self.channel_mults)):
            for _ in range(self.num_res_blocks):
                h = self.down_blocks[idx](h, time_emb)
                hs.append(h)
                idx += 1

            if i != len(self.channel_mults) - 1:  # Don't downsample at last level
                h = self.down_samples[i](h)
                hs.append(h)

        # Middle blocks
        h = self.mid_block1(h, time_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, time_emb)

        # Upsampling
        idx = 0
        for i in range(len(self.channel_mults)):
            for j in range(self.num_res_blocks + 1):
                if len(hs) > 0:
                    h = torch.cat([h, hs.pop()], dim=1)
                    h = self.up_blocks[idx](h, time_emb)
                    idx += 1

            if i != len(self.channel_mults) - 1:  # Don't upsample at last level
                h = self.up_samples[i](h)

        # Final output
        h = self.out_conv(h)

        return h
        
        # Store skip connections
        hs = [h]
        
        # Downsampling
        idx = 0
        for i in range(len(self.channel_mults)):
            for _ in range(self.num_res_blocks):
                h = self.down_blocks[idx](h, time_emb)
                hs.append(h)
                idx += 1

            if i != len(self.channel_mults) - 1:  # Don't downsample at last level
                h = self.down_samples[i](h)
                hs.append(h)
        
        # Middle
        h = self.mid_block1(h, time_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, time_emb)
        
        # Upsampling
        idx = 0
        for i in range(len(self.channel_mults)):
            for j in range(self.num_res_blocks + 1):
                if len(hs) > 0:
                    h = torch.cat([h, hs.pop()], dim=1)
                    h = self.up_blocks[idx](h, time_emb)
                    idx += 1

            if i != len(self.channel_mults) - 1:  # Don't upsample at last level
                h = self.up_samples[i](h)
        
        # Output
        h = self.out_conv(h)
        
        return h


def create_model(fast_mode=False):
    """
    Create the U-Net model with default parameters.
    
    Args:
        fast_mode: If True, uses smaller/faster configuration
    """
    if fast_mode:
        # Faster configuration: smaller model, fewer blocks
        return UNet(
            in_channels=1,
            base_channels=48,              # Reduced from 64
            channel_mults=(1, 2, 2),
            num_res_blocks=1,              # Reduced from 2
            time_emb_dim=128,              # Reduced from 256
            dropout=0.1,
            attention_resolutions=()
        )
    else:
        # Standard configuration
        return UNet(
            in_channels=1,
            base_channels=64,
            channel_mults=(1, 2, 2),
            num_res_blocks=2,
            time_emb_dim=256,
            dropout=0.1,
            attention_resolutions=()
        )

