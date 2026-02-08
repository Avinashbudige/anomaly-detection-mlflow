"""
Data Loading and Preprocessing Module
Handles image loading, preprocessing, and dataset generation for anomaly detection.
"""

import os
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch


class ImageDataset(Dataset):
    """Custom Dataset for loading and preprocessing images."""
    
    def __init__(self, image_paths, transform=None):
        """
        Initialize dataset.
        
        Args:
            image_paths: List of paths to images
            transform: Optional transforms to apply
        """
        self.image_paths = image_paths
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        if self.transform:
            image = self.transform(image)
        
        return torch.FloatTensor(image).flatten()


def load_image_data(data_dir, image_size=28, split_ratio=0.8, seed=42):
    """
    Load images from directory.
    
    Args:
        data_dir: Path to image directory
        image_size: Target size for resize
        split_ratio: Train/test split ratio
        seed: Random seed
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    image_paths = list(Path(data_dir).glob('*.jpg')) + list(Path(data_dir).glob('*.png'))
    
    if not image_paths:
        print(f"No images found in {data_dir}. Using synthetic data.")
        return generate_synthetic_data(n_samples=1000, image_size=image_size)
    
    images = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (image_size, image_size))
            img = img.astype(np.float32) / 255.0
            images.append(img.flatten())
    
    X = np.array(images)
    
    # Split data
    X_train, X_test = train_test_split(
        X, test_size=1-split_ratio, random_state=seed
    )
    
    # Labels (0 for normal, 1 for anomaly) - placeholder
    y_train = np.zeros(len(X_train))
    y_test = np.zeros(len(X_test))
    
    return X_train, X_test, y_train, y_test


def generate_synthetic_data(n_samples=1000, image_size=28, n_anomalies=100):
    """
    Generate synthetic image data for testing.
    
    Args:
        n_samples: Total number of samples
        image_size: Image dimension (square)
        n_anomalies: Number of anomalous samples
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    np.random.seed(42)
    
    # Normal samples: smooth gradients
    normal = np.random.rand(n_samples - n_anomalies, image_size, image_size)
    
    # Anomalous samples: random noise/patterns
    anomalies = np.random.rand(n_anomalies, image_size, image_size) * 2
    
    X = np.vstack([normal, anomalies]).reshape(-1, image_size * image_size)
    y = np.hstack([np.zeros(n_samples - n_anomalies), np.ones(n_anomalies)])
    
    # Shuffle
    idx = np.random.permutation(len(X))
    X = X[idx]
    y = y[idx]
    
    # Train/test split (80/20)
    split = int(0.8 * len(X))
    return X[:split], X[split:], y[:split], y[split:]


def create_dataloader(X, batch_size=32, shuffle=True):
    """
    Create PyTorch DataLoader from numpy array.
    
    Args:
        X: Input data (numpy array)
        batch_size: Batch size
        shuffle: Whether to shuffle data
    
    Returns:
        DataLoader object
    """
    X_tensor = torch.FloatTensor(X)
    dataset = torch.utils.data.TensorDataset(X_tensor)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
