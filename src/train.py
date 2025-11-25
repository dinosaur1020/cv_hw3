"""
Training Script for MNIST DDPM
Trains the diffusion model with EMA and checkpointing.
Optimized for Mac M3 GPU (MPS).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import argparse
from tqdm import tqdm
import time
from datetime import datetime

from model import create_model
from diffusion import GaussianDiffusion
from dataset import get_dataloader
from utils import EMA, save_checkpoint, load_checkpoint, get_device, count_parameters, create_grid
from PIL import Image


def train_epoch(model, diffusion, dataloader, optimizer, device, ema=None, use_amp=False):
    """
    Train for one epoch.
    
    Args:
        model: U-Net model
        diffusion: GaussianDiffusion object
        dataloader: Training data loader
        optimizer: Optimizer
        device: Device to train on
        ema: EMA object (optional)
        use_amp: Use automatic mixed precision (faster training)
    
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0
    
    # Create gradient scaler for mixed precision training
    scaler = torch.cuda.amp.GradScaler() if use_amp and device != 'cpu' else None
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch_idx, images in enumerate(progress_bar):
        images = images.to(device)
        batch_size = images.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device).long()
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision if enabled
        if use_amp and device != 'cpu':
            with torch.cuda.amp.autocast():
                loss = diffusion.p_losses(model, images, t)
            
            # Backward pass with gradient scaling
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            # Standard training
            loss = diffusion.p_losses(model, images, t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        # Update EMA
        if ema is not None:
            ema.update(model)
        
        total_loss += loss.item()
        
        # Update progress bar
        progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    return total_loss / len(dataloader)


def main(args):
    """Main training function."""
    
    # Set device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create model
    print("Creating model...")
    if args.fast_mode:
        print("Using FAST MODE (smaller model, faster training)")
    model = create_model(fast_mode=args.fast_mode).to(device)
    num_params = count_parameters(model)
    print(f"Model parameters: {num_params:,}")
    
    # Create diffusion
    diffusion = GaussianDiffusion(
        timesteps=args.timesteps,
        schedule=args.schedule,
        device=device
    )
    
    # Create data loader
    print(f"Loading data from {args.data_dir}...")
    dataloader = get_dataloader(
        args.data_dir,
        batch_size=args.batch_size,
        shuffle=True
    )
    print(f"Dataset size: {len(dataloader.dataset)}")
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Create learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # Create EMA
    ema = EMA(model, decay=args.ema_decay)
    
    # Load checkpoint if specified
    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(model, ema, optimizer, args.resume, device)

    # Create timestamped run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"runs/run_{timestamp}"
    checkpoint_dir = os.path.join(run_dir, "checkpoint")
    sample_dir = os.path.join(run_dir, "sample")

    # Create directories
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)
    
    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Run directory: {run_dir}")
    print(f"Checkpoints will be saved to: {checkpoint_dir}")
    print(f"Samples will be saved to: {sample_dir}")
    best_loss = float('inf')
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start_time = time.time()
        
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Train for one epoch
        avg_loss = train_epoch(model, diffusion, dataloader, optimizer, device, ema, use_amp=args.use_amp)
        
        # Update learning rate
        scheduler.step()
        
        epoch_time = time.time() - epoch_start_time
        print(f"Epoch {epoch + 1} completed in {epoch_time:.2f}s")
        print(f"Average loss: {avg_loss:.4f}")

        # Save checkpoint every epoch
        checkpoint_path = os.path.join(
            checkpoint_dir,
            f"checkpoint_epoch_{epoch + 1}.pt"
        )
        save_checkpoint(model, ema, optimizer, epoch + 1, avg_loss, checkpoint_path)

        # Generate and save samples every N epochs
        if (epoch + 1) % args.sample_interval == 0 or (epoch + 1) == args.epochs:
            print("Generating samples...")
            model.eval()

            # Apply EMA weights for generation
            ema.apply_shadow(model)

            # Generate 16 samples (4x4 grid)
            with torch.no_grad():
                samples = diffusion.sample(
                    model,
                    batch_size=16,
                    channels=1,
                    image_size=28
                )

            # Restore original weights
            ema.restore(model)
            model.train()

            # Create grid (4x4)
            grid = create_grid(samples, nrow=4)

            # Save grid as PNG
            sample_path = os.path.join(
                sample_dir,
                f"samples_epoch_{epoch + 1}.png"
            )
            Image.fromarray(grid).save(sample_path)
            print(f"Samples saved to {sample_path}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(checkpoint_dir, "best_model.pt")
            save_checkpoint(model, ema, optimizer, epoch + 1, avg_loss, best_path)
            print(f"New best model saved with loss: {best_loss:.4f}")
    
    print("\nTraining completed!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"All results saved in: {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MNIST DDPM")
    
    # Data parameters
    parser.add_argument("--data_dir", type=str, default="/Users/dinoting/Cv_hw333/mnist",
                        help="Path to MNIST dataset directory")
    
    # Model parameters
    parser.add_argument("--timesteps", type=int, default=1000,
                        help="Number of diffusion timesteps (use 500 for faster training)")
    parser.add_argument("--schedule", type=str, default="cosine",
                        choices=["cosine", "linear"],
                        help="Beta schedule type")
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=300,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size for training")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay for AdamW")
    parser.add_argument("--ema_decay", type=float, default=0.9999,
                        help="EMA decay rate")
    
    # Speed optimization parameters
    parser.add_argument("--fast_mode", action="store_true",
                        help="Use smaller model for faster training (48 base channels, 1 res block)")
    parser.add_argument("--use_amp", action="store_true",
                        help="Use automatic mixed precision for faster training (experimental)")
    parser.add_argument("--sample_interval", type=int, default=5,
                        help="Generate samples every N epochs (default: 5, use 10 for faster)")
    
    # Checkpoint parameters
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    main(args)

