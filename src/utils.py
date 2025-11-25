"""
Utility Functions
Helper functions for EMA, checkpointing, and image processing.
"""

import torch
import os
from PIL import Image
import numpy as np
from copy import deepcopy


class EMA:
    """
    Exponential Moving Average for model parameters.
    Helps stabilize training and improve generation quality.
    """
    
    def __init__(self, model, decay=0.9999):
        """
        Args:
            model: Model to track
            decay: EMA decay rate (higher = slower adaptation)
        """
        self.decay = decay
        self.shadow = {}
        self.original = {}
        
        # Initialize shadow parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, model):
        """Update EMA parameters."""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self, model):
        """Apply EMA parameters to model (for evaluation)."""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.original[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self, model):
        """Restore original parameters to model."""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.original
                param.data = self.original[name]
        self.original = {}
    
    def state_dict(self):
        """Return state dict for saving."""
        return {'decay': self.decay, 'shadow': self.shadow}
    
    def load_state_dict(self, state_dict):
        """Load state dict."""
        self.decay = state_dict['decay']
        self.shadow = state_dict['shadow']


def save_checkpoint(model, ema, optimizer, epoch, loss, save_path):
    """
    Save training checkpoint.
    
    Args:
        model: Model to save
        ema: EMA object
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        save_path: Path to save checkpoint
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'ema_state_dict': ema.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")


def load_checkpoint(model, ema, optimizer, load_path, device):
    """
    Load training checkpoint.
    
    Args:
        model: Model to load into
        ema: EMA object
        optimizer: Optimizer
        load_path: Path to load checkpoint from
        device: Device to load to
    
    Returns:
        Starting epoch
    """
    if not os.path.exists(load_path):
        print(f"No checkpoint found at {load_path}")
        return 0
    
    checkpoint = torch.load(load_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    ema.load_state_dict(checkpoint['ema_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    
    print(f"Checkpoint loaded from {load_path}, starting from epoch {epoch}")
    return epoch


def save_images(images, save_dir, start_idx=0):
    """
    Save images as PNG files.
    
    Args:
        images: Tensor of images [B, C, H, W] in range [-1, 1]
        save_dir: Directory to save images
        start_idx: Starting index for filenames
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Denormalize from [-1, 1] to [0, 255]
    images = ((images + 1) * 127.5).clamp(0, 255).to(torch.uint8)
    images = images.cpu().numpy()
    
    for i, img in enumerate(images):
        # If grayscale, convert to RGB by duplicating channels
        if img.shape[0] == 1:
            img = np.repeat(img, 3, axis=0)
        
        # Convert from CHW to HWC
        img = np.transpose(img, (1, 2, 0))
        
        # Save as PNG
        filename = f"{start_idx + i + 1:05d}.png"
        filepath = os.path.join(save_dir, filename)
        Image.fromarray(img).save(filepath)


def create_grid(images, nrow=8):
    """
    Create a grid of images for visualization.
    
    Args:
        images: List of image tensors or single tensor [N, C, H, W]
        nrow: Number of images per row
    
    Returns:
        Grid image as numpy array
    """
    if isinstance(images, list):
        images = torch.cat(images, dim=0)
    
    # Denormalize from [-1, 1] to [0, 1]
    images = (images + 1) / 2
    images = images.clamp(0, 1)
    
    batch_size, channels, height, width = images.shape
    ncol = batch_size // nrow
    
    # Create grid
    grid = torch.zeros((channels, height * ncol, width * nrow))
    
    for idx in range(batch_size):
        row = idx // nrow
        col = idx % nrow
        grid[:, row*height:(row+1)*height, col*width:(col+1)*width] = images[idx]
    
    # Convert to RGB if grayscale
    if channels == 1:
        grid = grid.repeat(3, 1, 1)
    
    # Convert to numpy and scale to [0, 255]
    grid = (grid.cpu().numpy() * 255).astype(np.uint8)
    grid = np.transpose(grid, (1, 2, 0))
    
    return grid


def get_device():
    """
    Get the best available device (MPS for Mac M3, CUDA for NVIDIA, or CPU).
    
    Returns:
        Device string ('mps', 'cuda', or 'cpu')
    """
    if torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'


def count_parameters(model):
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
    
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

