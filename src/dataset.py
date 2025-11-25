"""
MNIST Dataset Loader
Loads MNIST images from PNG files and preprocesses them for training.
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class MNISTDataset(Dataset):
    """
    Custom MNIST dataset loader that reads from PNG files.
    Converts RGB to grayscale and normalizes to [-1, 1].
    """
    
    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir: Directory containing PNG files (00001.png to 60000.png)
            transform: Optional transform to be applied on a sample
        """
        self.data_dir = data_dir
        self.image_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
        
        # Default transform: RGB -> Grayscale -> Normalize to [-1, 1]
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),  # Convert RGB to grayscale
                transforms.ToTensor(),  # Convert to tensor [0, 1]
                transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
            ])
        else:
            self.transform = transform
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.data_dir, self.image_files[idx])
        image = Image.open(img_path)
        
        if self.transform:
            image = self.transform(image)
        
        return image


def get_dataloader(data_dir, batch_size=128, shuffle=True, num_workers=4):
    """
    Create a DataLoader for the MNIST dataset.
    
    Args:
        data_dir: Directory containing MNIST PNG files
        batch_size: Batch size for training
        shuffle: Whether to shuffle the data
        num_workers: Number of worker processes for data loading
    
    Returns:
        DataLoader object
    """
    dataset = MNISTDataset(data_dir)
    
    # For Mac M3, set num_workers to 0 to avoid multiprocessing issues with MPS
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # Set to 0 for MPS compatibility
        pin_memory=False  # MPS doesn't support pin_memory
    )
    
    return dataloader

