"""
Model definitions for federated learning.
"""

from .linreg_model import LinearRegressionModel
from .pytorch_cnn import SimpleCNN

__all__ = ['LinearRegressionModel', 'SimpleCNN']

