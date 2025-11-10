"""
Linear Regression model for federated learning.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import numpy as np
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class LinearRegressionModel:
    """Simple linear regression model compatible with sklearn API."""
    
    def __init__(self, n_features: int, seed: Optional[int] = None):
        """
        Initialize linear regression model.
        
        Args:
            n_features: Number of input features
            seed: Random seed for initialization
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.n_features = n_features
        self.coef_ = np.random.randn(n_features) * 0.01
        self.intercept_ = 0.0
        
        logger.info(f"LinearRegressionModel initialized with {n_features} features")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        return X @ self.coef_ + self.intercept_
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute R² score.
        
        Args:
            X: Input features
            y: True labels
            
        Returns:
            R² score
        """
        predictions = self.predict(X)
        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute MSE loss.
        
        Args:
            X: Input features
            y: True labels
            
        Returns:
            MSE loss
        """
        predictions = self.predict(X)
        return np.mean((predictions - y) ** 2)

