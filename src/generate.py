"""
Image Generation Script
Generate images using trained DDPM model and create visualization grid.
"""

import torch
import argparse
import os
from tqdm import tqdm
from PIL import Image
import numpy as np

from model import create_model
from diffusion import GaussianDiffusion
from utils import EMA, save_images, create_grid, get_device


def load_model(checkpoint_path, device, fast_mode=False):
    """
    Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
        fast_mode: Whether the model was trained in fast mode
    
    Returns:
        Model with EMA weights applied
    """
    print(f"Loading model from {checkpoint_path}...")
    
    # Create model
    model = create_model(fast_mode=fast_mode).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create EMA and load shadow parameters
    ema = EMA(model)
    ema.load_state_dict(checkpoint['ema_state_dict'])
    
    # Apply EMA weights to model
    ema.apply_shadow(model)
    
    model.eval()
    print("Model loaded successfully!")
    
    return model


def generate_images(model, diffusion, num_images, batch_size, device, save_dir, start_idx=0):
    """
    Generate images and save them.
    
    Args:
        model: Trained model
        diffusion: GaussianDiffusion object
        num_images: Number of images to generate
        batch_size: Batch size for generation
        device: Device to generate on
        save_dir: Directory to save images
        start_idx: Starting index for image filenames
    """
    print(f"\nGenerating {num_images} RGB images (starting from index {start_idx + 1})...")
    os.makedirs(save_dir, exist_ok=True)

    num_batches = (num_images + batch_size - 1) // batch_size
    images_generated = start_idx

    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="Generating images"):
            # Calculate batch size for this iteration
            current_batch_size = min(batch_size, num_images - images_generated)

            # Generate RGB images starting from RGB noise
            generated_rgb = diffusion.sample(
                model,
                batch_size=current_batch_size,
                channels=3,  # Start from RGB noise
                image_size=28
            )

            # Save RGB images
            save_images(generated_rgb, save_dir, start_idx=images_generated)

            images_generated += current_batch_size
    
    print(f"Generated {images_generated} images saved to {save_dir}")


def generate_visualization_grid(model, diffusion, device, save_path):
    """
    Generate visualization grid showing diffusion process.
    Creates 8 samples with 8 timesteps each (64 images total in 8x8 grid).
    
    Args:
        model: Trained model
        diffusion: GaussianDiffusion object
        device: Device to generate on
        save_path: Path to save the grid image
    """
    print("\nGenerating visualization grid...")
    
    batch_size = 8
    num_timesteps = 8
    
    # Start from pure RGB noise
    img = torch.randn((batch_size, 3, 28, 28), device=device)
    
    # Calculate timestep intervals
    timestep_interval = diffusion.timesteps // (num_timesteps - 1)
    timesteps_to_record = [diffusion.timesteps - 1 - i * timestep_interval for i in range(num_timesteps - 1)]
    timesteps_to_record.append(0)  # Always include final step
    timesteps_to_record = sorted(timesteps_to_record, reverse=True)
    
    print(f"Recording timesteps: {timesteps_to_record}")
    
    # Generate with intermediate steps
    all_images = []
    
    with torch.no_grad():
        for i in reversed(range(0, diffusion.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            img = diffusion.p_sample(model, img, t)
            
            # Record this timestep if needed
            if i in timesteps_to_record:
                all_images.append(img.cpu().clone())
    
    # Reverse to show progression from noise to image
    all_images = list(reversed(all_images))
    
    # Reshape: [timesteps, batch, C, H, W] -> [batch * timesteps, C, H, W]
    # We want each row to show one sample's progression
    grid_images = []
    for batch_idx in range(batch_size):
        for timestep_idx in range(len(all_images)):
            grid_images.append(all_images[timestep_idx][batch_idx:batch_idx+1])
    
    grid_images = torch.cat(grid_images, dim=0)

    # Images are already RGB from RGB diffusion process
    # Create grid (8 rows x 8 columns)
    grid = create_grid(grid_images, nrow=8)
    
    # Save grid
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    Image.fromarray(grid).save(save_path)
    print(f"Visualization grid saved to {save_path}")


def main(args):
    """Main generation function."""
    
    # Set device
    device = get_device()
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(args.checkpoint, device, fast_mode=args.fast_mode)
    
    # Create diffusion
    diffusion = GaussianDiffusion(
        timesteps=args.timesteps,
        schedule=args.schedule,
        device=device
    )
    
    # Generate images
    if args.num_images > 0:
        generate_images(
            model,
            diffusion,
            num_images=args.num_images,
            batch_size=args.batch_size,
            device=device,
            save_dir=args.save_dir,
            start_idx=args.start_idx
        )
    
    # Generate visualization grid
    if args.generate_grid:
        grid_path = os.path.join(args.save_dir, "diffusion_process_grid.png")
        generate_visualization_grid(model, diffusion, device, grid_path)
    
    print("\nGeneration completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images with MNIST DDPM")
    
    # Model parameters
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--timesteps", type=int, default=1000,
                        help="Number of diffusion timesteps (must match training)")
    parser.add_argument("--schedule", type=str, default="cosine",
                        choices=["cosine", "linear"],
                        help="Beta schedule type")
    parser.add_argument("--fast_mode", action="store_true",
                        help="Use if model was trained with --fast_mode")
    
    # Generation parameters
    parser.add_argument("--num_images", type=int, default=10000,
                        help="Number of images to generate")
    parser.add_argument("--start_idx", type=int, default=0,
                        help="Starting index for image filenames (default: 0)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for generation")
    parser.add_argument("--save_dir", type=str, default="generated_images",
                        help="Directory to save generated images")
    
    # Visualization
    parser.add_argument("--generate_grid", action="store_true",
                        help="Generate visualization grid for report")
    
    args = parser.parse_args()
    
    main(args)

