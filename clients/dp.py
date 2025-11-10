"""
Differential Privacy utilities for federated learning.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import numpy as np
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


class DifferentialPrivacy:
    """Differential Privacy implementation for gradient clipping and noise addition."""
    
    def __init__(self, sigma: float = 1.0, clip_norm: float = 1.0):
        """
        Initialize differential privacy mechanism.
        
        Args:
            sigma: Standard deviation of Gaussian noise
            clip_norm: L2 norm clipping threshold
        """
        self.sigma = sigma
        self.clip_norm = clip_norm
        logger.info(f"DifferentialPrivacy initialized: sigma={sigma}, clip_norm={clip_norm}")
    
    def clip_gradients(self, gradients: Dict[str, Any]) -> Dict[str, Any]:
        """
        Clip gradients to have L2 norm <= clip_norm.
        
        Args:
            gradients: Dictionary of gradients (numpy arrays or tensors)
            
        Returns:
            Clipped gradients
        """
        clipped = {}
        total_norm = 0.0
        
        # Calculate total L2 norm
        for key, grad in gradients.items():
            if isinstance(grad, np.ndarray):
                total_norm += np.sum(grad ** 2)
            else:
                # PyTorch tensor
                total_norm += grad.pow(2).sum().item()
        
        total_norm = np.sqrt(total_norm)
        
        # Clip if norm exceeds threshold
        if total_norm > self.clip_norm:
            clip_factor = self.clip_norm / total_norm
            for key, grad in gradients.items():
                if isinstance(grad, np.ndarray):
                    clipped[key] = grad * clip_factor
                else:
                    clipped[key] = grad * clip_factor
            logger.debug(f"Gradients clipped: norm {total_norm:.4f} -> {self.clip_norm:.4f}")
        else:
            clipped = gradients
        
        return clipped
    
    def add_noise(self, gradients: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add Gaussian noise to gradients.
        
        Args:
            gradients: Dictionary of gradients
            
        Returns:
            Noisy gradients
        """
        noisy = {}
        
        for key, grad in gradients.items():
            if isinstance(grad, np.ndarray):
                noise = np.random.normal(0, self.sigma, size=grad.shape)
                noisy[key] = grad + noise
            else:
                # PyTorch tensor
                import torch
                noise = torch.normal(0, self.sigma, size=grad.shape)
                noisy[key] = grad + noise
        
        logger.debug(f"Gaussian noise (sigma={self.sigma}) added to gradients")
        return noisy
    
    def apply_dp(self, gradients: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply full DP mechanism: clip then add noise.
        
        Args:
            gradients: Dictionary of gradients
            
        Returns:
            Differentially private gradients
        """
        clipped = self.clip_gradients(gradients)
        noisy = self.add_noise(clipped)
        return noisy

