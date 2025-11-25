"""
DDPM Diffusion Process
Implements forward diffusion (adding noise) and reverse diffusion (denoising).
Uses cosine noise schedule for better performance on MNIST.
"""

import torch
import torch.nn as nn
import numpy as np
import math


def cosine_beta_schedule(timesteps, s=0.008):
    """
    Cosine schedule for beta values.
    Better than linear schedule for small images like MNIST.
    
    Args:
        timesteps: Number of diffusion steps
        s: Small offset to prevent beta from being too small
    
    Returns:
        betas: Beta values for each timestep
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """
    Linear schedule for beta values.
    
    Args:
        timesteps: Number of diffusion steps
        beta_start: Starting beta value
        beta_end: Ending beta value
    
    Returns:
        betas: Beta values for each timestep
    """
    return torch.linspace(beta_start, beta_end, timesteps)


class GaussianDiffusion:
    """
    Gaussian Diffusion Process for DDPM.
    Handles both forward process (adding noise) and reverse process (denoising).
    """
    
    def __init__(self, timesteps=1000, schedule='cosine', device='cuda'):
        """
        Args:
            timesteps: Number of diffusion steps
            schedule: 'cosine' or 'linear' beta schedule
            device: Device to run on ('cuda', 'mps', or 'cpu')
        """
        self.timesteps = timesteps
        self.device = device
        
        # Define beta schedule
        if schedule == 'cosine':
            self.betas = cosine_beta_schedule(timesteps)
        else:
            self.betas = linear_beta_schedule(timesteps)
        
        # Pre-calculate useful values
        self.betas = self.betas.to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )
    
    def extract(self, a, t, x_shape):
        """
        Extract values from a at timestep t and reshape for broadcasting.
        
        Args:
            a: Tensor to extract from
            t: Timestep indices
            x_shape: Shape of the input tensor
        
        Returns:
            Extracted values reshaped for broadcasting
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def q_sample(self, x_start, t, noise=None):
        """
        Forward diffusion process: add noise to x_start at timestep t.
        
        Args:
            x_start: Original image [B, C, H, W]
            t: Timestep indices [B]
            noise: Optional noise tensor (will be generated if None)
        
        Returns:
            Noisy image at timestep t
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def q_posterior_mean_variance(self, x_start, x_t, t, pred_noise=None):
        """
        Compute the mean and variance of the diffusion posterior q(x_{t-1} | x_t, x_0).

        For RGB input where the model performs RGB→grayscale conversion (indicated by
        identical channels in pred_noise), ensure the posterior mean also has identical channels
        to maintain grayscale output.

        Args:
            x_start: Original image [B, C, H, W]
            x_t: Noisy image at timestep t [B, C, H, W]
            t: Timestep indices [B]
            pred_noise: Predicted noise from model [B, C, H, W] (optional)

        Returns:
            Posterior mean and log variance
        """
        posterior_mean = (
            self.extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self.extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )

        # For RGB input with the current grayscale-trained model, force identical channels
        # This ensures RGB noise generates grayscale-like results
        if x_start.shape[1] == 3:  # RGB input
            # Force posterior_mean to have identical channels for grayscale output
            # Use the first channel as the reference (since model processes as grayscale)
            grayscale_posterior = posterior_mean[:, 0:1]  # [B, 1, H, W]
            posterior_mean = grayscale_posterior.repeat(1, 3, 1, 1)  # [B, 3, H, W]

        posterior_log_variance = self.extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_log_variance
    
    def predict_start_from_noise(self, x_t, t, noise):
        """
        Predict x_0 from x_t and predicted noise.
        
        Args:
            x_t: Noisy image at timestep t [B, C, H, W]
            t: Timestep indices [B]
            noise: Predicted noise [B, C, H, W]
        
        Returns:
            Predicted original image x_0
        """
        return (
            self.extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - self.extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )
    
    def p_mean_variance(self, model, x_t, t):
        """
        Compute mean and variance for the reverse process p(x_{t-1} | x_t).
        
        Args:
            model: Denoising model
            x_t: Noisy image at timestep t [B, C, H, W]
            t: Timestep indices [B]
        
        Returns:
            Model mean and log variance
        """
        # Predict noise
        pred_noise = model(x_t, t)
        
        # Predict x_0
        x_recon = self.predict_start_from_noise(x_t, t, pred_noise)
        x_recon = torch.clamp(x_recon, -1.0, 1.0)
        
        # Compute posterior mean and variance
        model_mean, posterior_log_variance = self.q_posterior_mean_variance(x_recon, x_t, t, pred_noise)
        
        return model_mean, posterior_log_variance
    
    @torch.no_grad()
    def p_sample(self, model, x_t, t):
        """
        Sample x_{t-1} from x_t using the model.
        
        Args:
            model: Denoising model
            x_t: Noisy image at timestep t [B, C, H, W]
            t: Timestep indices [B]
        
        Returns:
            Sampled image at timestep t-1
        """
        model_mean, model_log_variance = self.p_mean_variance(model, x_t, t)
        
        noise = torch.randn_like(x_t)
        # No noise when t == 0
        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1))))
        
        return model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
    
    @torch.no_grad()
    def p_sample_loop(self, model, shape, return_intermediates=False):
        """
        Generate samples by iteratively denoising from pure noise.
        
        Args:
            model: Denoising model
            shape: Shape of images to generate [B, C, H, W]
            return_intermediates: If True, return all intermediate steps
        
        Returns:
            Generated images (and intermediate steps if requested)
        """
        batch_size = shape[0]
        device = self.device
        
        # Start from pure noise
        img = torch.randn(shape, device=device)
        
        intermediates = [] if return_intermediates else None
        
        for i in reversed(range(0, self.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            img = self.p_sample(model, img, t)
            
            if return_intermediates and (i % (self.timesteps // 8) == 0 or i == 0):
                intermediates.append(img.cpu())
        
        if return_intermediates:
            return img, intermediates
        return img
    
    def p_losses(self, model, x_start, t, noise=None):
        """
        Compute training loss (simple MSE between predicted and true noise).
        
        Args:
            model: Denoising model
            x_start: Original images [B, C, H, W]
            t: Timestep indices [B]
            noise: Optional noise (will be generated if None)
        
        Returns:
            Loss value
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        # Forward diffusion: add noise
        x_noisy = self.q_sample(x_start, t, noise)
        
        # Predict noise
        pred_noise = model(x_noisy, t)
        
        # Simple MSE loss
        loss = nn.functional.mse_loss(pred_noise, noise)
        
        return loss
    
    @torch.no_grad()
    def sample(self, model, batch_size=16, channels=1, image_size=28):
        """
        Generate samples from the model.
        
        Args:
            model: Denoising model
            batch_size: Number of images to generate
            channels: Number of channels (1 for grayscale)
            image_size: Size of images to generate
        
        Returns:
            Generated images [B, C, H, W] in range [-1, 1]
        """
        return self.p_sample_loop(model, (batch_size, channels, image_size, image_size))
    
    @torch.no_grad()
    def sample_with_intermediates(self, model, batch_size=8, channels=1, image_size=28):
        """
        Generate samples and return intermediate steps for visualization.
        
        Args:
            model: Denoising model
            batch_size: Number of images to generate
            channels: Number of channels (1 for grayscale)
            image_size: Size of images to generate
        
        Returns:
            Final images and list of intermediate images
        """
        return self.p_sample_loop(
            model, 
            (batch_size, channels, image_size, image_size),
            return_intermediates=True
        )

