"""
PyTorch CNN model for federated learning (MNIST).

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SimpleCNN(nn.Module):
    """Simple CNN for MNIST classification (trainable on CPU)."""
    
    def __init__(self, input_size: int = 784, num_classes: int = 10, seed: Optional[int] = None):
        """
        Initialize CNN model.
        
        Args:
            input_size: Input feature size (28*28 for MNIST)
            num_classes: Number of output classes
            seed: Random seed for initialization
        """
        super(SimpleCNN, self).__init__()
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # For flattened MNIST (784 features), use a simple MLP
        # If you want actual CNN, reshape input to (1, 28, 28) first
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.2)
        
        # Loss function
        self.loss_fn = nn.CrossEntropyLoss()
        
        logger.info(f"SimpleCNN initialized: input_size={input_size}, num_classes={num_classes}")
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (flattened images)
            
        Returns:
            Output logits
        """
        # Reshape if needed (for batch processing)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

