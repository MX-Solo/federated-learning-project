"""
Data utilities for generating and loading datasets.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def generate_synthetic_linreg_data(
    n_samples: int,
    n_features: int = 10,
    noise_std: float = 0.1,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic linear regression data: y = 2x + noise.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        noise_std: Standard deviation of noise
        seed: Random seed
        
    Returns:
        Tuple of (X, y) data
    """
    if seed is not None:
        np.random.seed(seed)
    
    X = np.random.randn(n_samples, n_features)
    # True coefficients: y = 2*x1 + 2*x2 + ... + noise
    true_coef = np.ones(n_features) * 2.0
    y = X @ true_coef + np.random.randn(n_samples) * noise_std
    
    return X, y


def load_mnist_data(
    n_samples_per_client: int = 100,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load MNIST data for CNN training.
    
    Args:
        n_samples_per_client: Number of samples per client
        seed: Random seed
        
    Returns:
        Tuple of (X, y) data
    """
    try:
        from torchvision import datasets, transforms
        
        if seed is not None:
            np.random.seed(seed)
            import random
            random.seed(seed)
            import torch
            torch.manual_seed(seed)
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        dataset = datasets.MNIST(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )
        
        # Sample random subset
        indices = np.random.choice(len(dataset), n_samples_per_client, replace=False)
        X_list = []
        y_list = []
        
        for idx in indices:
            img, label = dataset[idx]
            X_list.append(img.numpy().flatten())
            y_list.append(label)
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        logger.info(f"Loaded {len(X)} MNIST samples")
        return X, y
        
    except ImportError:
        logger.warning("torchvision not available, generating synthetic MNIST-like data")
        # Fallback: generate synthetic data
        if seed is not None:
            np.random.seed(seed)
        
        X = np.random.rand(n_samples_per_client, 28 * 28).astype(np.float32)
        y = np.random.randint(0, 10, size=n_samples_per_client)
        
        return X, y


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    split_type: str = 'iid',
    seed: Optional[int] = None
) -> list:
    """
    Split data among clients.
    
    Args:
        X: Features
        y: Labels
        n_clients: Number of clients
        split_type: 'iid' or 'non_iid'
        seed: Random seed
        
    Returns:
        List of (X_client, y_client) tuples for each client
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_samples = len(X)
    samples_per_client = n_samples // n_clients
    
    if split_type == 'iid':
        # Shuffle and split evenly
        indices = np.random.permutation(n_samples)
        client_data = []
        for i in range(n_clients):
            start_idx = i * samples_per_client
            end_idx = (i + 1) * samples_per_client if i < n_clients - 1 else n_samples
            client_indices = indices[start_idx:end_idx]
            client_data.append((X[client_indices], y[client_indices]))
    else:
        # Non-IID: sort by label and assign
        sorted_indices = np.argsort(y)
        client_data = []
        for i in range(n_clients):
            start_idx = i * samples_per_client
            end_idx = (i + 1) * samples_per_client if i < n_clients - 1 else n_samples
            client_indices = sorted_indices[start_idx:end_idx]
            client_data.append((X[client_indices], y[client_indices]))
    
    return client_data

