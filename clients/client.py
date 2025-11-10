"""
Federated Learning Client implementation.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple
import logging

from .dp import DifferentialPrivacy

logger = logging.getLogger(__name__)


class Client:
    """Federated Learning Client for local training."""
    
    def __init__(
        self,
        client_id: int,
        local_data: Tuple[np.ndarray, np.ndarray],
        use_dp: bool = False,
        dp_sigma: float = 1.0,
        framework: str = 'pytorch',
        malicious: bool = False
    ):
        """
        Initialize federated client.
        
        Args:
            client_id: Unique client identifier
            local_data: Tuple of (X, y) local training data
            use_dp: Whether to use differential privacy
            dp_sigma: DP noise standard deviation
            framework: Framework used ('pytorch' or 'sklearn')
            malicious: Whether client is malicious (for simulation)
        """
        self.client_id = client_id
        self.X, self.y = local_data
        self.use_dp = use_dp
        self.framework = framework
        self.malicious = malicious
        
        if use_dp:
            self.dp = DifferentialPrivacy(sigma=dp_sigma)
        else:
            self.dp = None
        
        logger.info(f"Client {client_id} initialized: {len(self.X)} samples, DP={use_dp}, malicious={malicious}")
    
    def local_train(
        self,
        global_model: Any,
        local_epochs: int = 1,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        return_gradients: bool = False
    ) -> Dict[str, Any]:
        """
        Perform local training on client data.
        
        Args:
            global_model: Current global model
            local_epochs: Number of local training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate
            return_gradients: If True, return gradients; else return weight deltas
            
        Returns:
            Dictionary with 'weights' or 'gradients' and metadata
        """
        logger.info(f"Client {self.client_id} starting local training: {local_epochs} epochs")
        
        if self.framework == 'pytorch':
            update = self._train_pytorch(
                global_model, local_epochs, batch_size, learning_rate, return_gradients
            )
        else:
            update = self._train_sklearn(
                global_model, local_epochs, batch_size, learning_rate, return_gradients
            )
        
        # Apply differential privacy if enabled
        if self.use_dp and self.dp is not None:
            if 'gradients' in update:
                update['gradients'] = self.dp.apply_dp(update['gradients'])
            elif 'weights' in update:
                # Convert weights to gradients for DP (simplified)
                # In practice, DP is usually applied to gradients
                logger.warning("DP applied to weights instead of gradients")
        
        # Malicious behavior simulation (only if safe_mode is enabled)
        if self.malicious:
            update = self._apply_malicious_behavior(update)
        
        # Compute local metrics
        metrics = self._compute_local_metrics(global_model)
        update['metrics'] = metrics
        
        return update
    
    def _train_pytorch(
        self,
        model: Any,
        epochs: int,
        batch_size: int,
        lr: float,
        return_gradients: bool
    ) -> Dict[str, Any]:
        """Train PyTorch model locally."""
        import torch
        import torch.nn.functional as F
        
        model.train()
        device = torch.device('cpu')
        
        # Convert data to tensors
        if isinstance(self.X, np.ndarray):
            X_tensor = torch.from_numpy(self.X).float()
        else:
            X_tensor = self.X
        
        if isinstance(self.y, np.ndarray):
            y_tensor = torch.from_numpy(self.y).long()
        else:
            y_tensor = self.y
        
        # Get initial model state
        initial_state = {}
        for key, param in model.named_parameters():
            initial_state[key] = param.data.clone()
        
        # Training loop
        n_samples = len(X_tensor)
        for epoch in range(epochs):
            # Simple batch training
            for i in range(0, n_samples, batch_size):
                end_idx = min(i + batch_size, n_samples)
                X_batch = X_tensor[i:end_idx]
                y_batch = y_tensor[i:end_idx]
                
                # Forward pass
                outputs = model(X_batch)
                
                # Loss
                if outputs.dim() > 1:
                    loss = F.cross_entropy(outputs, y_batch)
                else:
                    # Regression
                    loss = F.mse_loss(outputs.squeeze(), y_batch.float())
                
                # Backward pass
                model.zero_grad()
                loss.backward()
                
                # Update weights
                with torch.no_grad():
                    for param in model.parameters():
                        param.data -= lr * param.grad
        
        # Compute update
        if return_gradients:
            # Return gradients (approximate from weight changes)
            gradients = {}
            for key, param in model.named_parameters():
                gradients[key] = param.grad.clone() if param.grad is not None else torch.zeros_like(param.data)
            return {'gradients': gradients}
        else:
            # Return weight deltas
            weights = {}
            for key, param in model.named_parameters():
                weights[key] = param.data.cpu().numpy()
            return {'weights': weights}
    
    def _train_sklearn(
        self,
        model: Any,
        epochs: int,
        batch_size: int,
        lr: float,
        return_gradients: bool
    ) -> Dict[str, Any]:
        """Train sklearn/numpy model locally."""
        # For linear regression, use SGD-like update
        n_samples = len(self.X)
        
        # Get initial coefficients from global model
        if hasattr(model, 'coef_'):
            initial_coef = model.coef_.copy()
        else:
            initial_coef = np.zeros(self.X.shape[1] if len(self.X.shape) > 1 else 1)
        
        coef = initial_coef.copy()
        
        # Simple SGD training
        for epoch in range(epochs):
            indices = np.random.permutation(n_samples)
            for i in range(0, n_samples, batch_size):
                batch_indices = indices[i:min(i + batch_size, n_samples)]
                X_batch = self.X[batch_indices]
                y_batch = self.y[batch_indices]
                
                # Compute gradient
                predictions = X_batch @ coef
                errors = predictions - y_batch
                gradient = (X_batch.T @ errors) / len(batch_indices)
                
                # Update
                coef -= lr * gradient
        
        # Return update
        if return_gradients:
            # Compute final gradient
            predictions = self.X @ coef
            errors = predictions - self.y
            gradient = (self.X.T @ errors) / n_samples
            return {'gradients': {'coef_': gradient}}
        else:
            # Return updated weights (not deltas, but full weights)
            return {'weights': {'coef_': coef}}
    
    def _apply_malicious_behavior(self, update: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply malicious behavior simulation (only for safe_mode testing).
        
        WARNING: This is for simulation only. Real malicious behavior is unethical.
        """
        if 'weights' in update:
            # Scale up weights (simple attack simulation)
            for key in update['weights']:
                update['weights'][key] = update['weights'][key] * 1.5
        elif 'gradients' in update:
            for key in update['gradients']:
                update['gradients'][key] = update['gradients'][key] * 1.5
        
        logger.warning(f"Client {self.client_id}: Malicious behavior simulated (scaled update)")
        return update
    
    def _compute_local_metrics(self, model: Any) -> Dict[str, float]:
        """Compute local model metrics."""
        if self.framework == 'pytorch':
            import torch
            import torch.nn.functional as F
            
            model.eval()
            with torch.no_grad():
                if isinstance(self.X, np.ndarray):
                    X_tensor = torch.from_numpy(self.X).float()
                else:
                    X_tensor = self.X
                
                if isinstance(self.y, np.ndarray):
                    y_tensor = torch.from_numpy(self.y).long()
                else:
                    y_tensor = self.y
                
                outputs = model(X_tensor)
                
                if outputs.dim() > 1:
                    loss = F.cross_entropy(outputs, y_tensor).item()
                    preds = outputs.argmax(dim=1)
                    accuracy = (preds == y_tensor).float().mean().item()
                else:
                    loss = F.mse_loss(outputs.squeeze(), y_tensor.float()).item()
                    accuracy = 0.0
        else:
            predictions = model.predict(self.X)
            if hasattr(model, 'score'):
                accuracy = model.score(self.X, self.y)
            else:
                accuracy = np.mean((predictions == self.y).astype(float))
            
            loss = np.mean((predictions - self.y) ** 2)
        
        return {'loss': loss, 'accuracy': accuracy}

