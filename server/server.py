"""
Federated Learning Server implementation.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np

from .aggregation import FedAvg, SecureAggregation
from .utils import save_model, save_metrics, setup_logging

logger = logging.getLogger(__name__)


class FederatedServer:
    """Federated Learning Server for coordinating training."""
    
    def __init__(
        self,
        initial_model: Any,
        aggregation_strategy: str = 'fedavg',
        secure_agg: str = 'none',
        output_dir: str = './output',
        framework: str = 'pytorch'
    ):
        """
        Initialize federated server.
        
        Args:
            initial_model: Initial global model
            aggregation_strategy: Aggregation method ('fedavg')
            secure_agg: Secure aggregation mode ('none', 'simulated', 'pysyft')
            output_dir: Directory for saving outputs
            framework: Framework used ('pytorch' or 'sklearn')
        """
        self.model = initial_model
        self.aggregation_strategy = aggregation_strategy
        self.secure_agg = secure_agg
        self.output_dir = output_dir
        self.framework = framework
        
        # Setup aggregation
        if secure_agg == 'simulated':
            self.aggregator = SecureAggregation()
        elif secure_agg == 'pysyft':
            try:
                # Placeholder for PySyft integration
                logger.warning("PySyft integration not fully implemented, using simulated")
                self.aggregator = SecureAggregation()
            except ImportError:
                logger.warning("PySyft not available, falling back to simulated")
                self.aggregator = SecureAggregation()
        else:
            self.aggregator = FedAvg()
        
        # Metrics storage
        self.metrics_history = []
        
        # Setup logging
        setup_logging(output_dir)
        logger.info(f"FederatedServer initialized with {aggregation_strategy}, secure_agg={secure_agg}")
    
    def broadcast_model(self) -> Any:
        """
        Broadcast current global model to clients.
        
        Returns:
            Current global model
        """
        logger.info("Broadcasting global model to clients")
        return self.model
    
    def collect_updates(self, client_updates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Collect updates from clients.
        
        Args:
            client_updates: List of updates from clients
            
        Returns:
            List of collected updates
        """
        logger.info(f"Collected {len(client_updates)} client updates")
        return client_updates
    
    def aggregate(self, updates: List[Dict[str, Any]], client_weights: Optional[List[float]] = None) -> Dict[str, Any]:
        """
        Aggregate client updates into global model.
        
        Args:
            updates: List of client updates
            client_weights: Optional weights for each client (for weighted averaging)
            
        Returns:
            Aggregated model parameters
        """
        logger.info(f"Aggregating {len(updates)} client updates")
        aggregated_params = self.aggregator.aggregate(updates, client_weights)
        return aggregated_params
    
    def update_model(self, aggregated_params: Dict[str, Any]):
        """
        Update global model with aggregated parameters.
        
        Args:
            aggregated_params: Aggregated parameters from clients
        """
        if self.framework == 'pytorch':
            import torch
            if hasattr(self.model, 'load_state_dict'):
                # Convert numpy arrays to torch tensors if needed
                state_dict = {}
                for key, value in aggregated_params.items():
                    if isinstance(value, np.ndarray):
                        state_dict[key] = torch.from_numpy(value).float()
                    else:
                        state_dict[key] = value
                self.model.load_state_dict(state_dict)
            else:
                # For simple models, update directly
                for key, value in aggregated_params.items():
                    if hasattr(self.model, key):
                        if isinstance(value, np.ndarray):
                            setattr(self.model, key, torch.from_numpy(value).float())
                        else:
                            setattr(self.model, key, value)
        else:
            # sklearn/numpy models
            for key, value in aggregated_params.items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
        
        logger.info("Global model updated")
    
    def evaluate(self, test_data: Optional[Any] = None, test_labels: Optional[Any] = None) -> Dict[str, float]:
        """
        Evaluate global model.
        
        Args:
            test_data: Test data (optional)
            test_labels: Test labels (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        if test_data is None:
            logger.warning("No test data provided, returning empty metrics")
            return {'loss': 0.0, 'accuracy': 0.0}
        
        if self.framework == 'pytorch':
            import torch
            self.model.eval()
            with torch.no_grad():
                if isinstance(test_data, np.ndarray):
                    test_data = torch.from_numpy(test_data).float()
                if isinstance(test_labels, np.ndarray):
                    test_labels = torch.from_numpy(test_labels).long()
                
                outputs = self.model(test_data)
                if hasattr(self.model, 'loss_fn'):
                    loss = self.model.loss_fn(outputs, test_labels).item()
                else:
                    import torch.nn.functional as F
                    loss = F.cross_entropy(outputs, test_labels).item()
                
                if outputs.dim() > 1:
                    preds = outputs.argmax(dim=1)
                    accuracy = (preds == test_labels).float().mean().item()
                else:
                    # Regression case
                    accuracy = 0.0
        else:
            # sklearn models
            predictions = self.model.predict(test_data)
            if hasattr(self.model, 'score'):
                accuracy = self.model.score(test_data, test_labels)
            else:
                accuracy = np.mean((predictions == test_labels).astype(float))
            
            if hasattr(self.model, 'loss'):
                loss = self.model.loss(test_data, test_labels)
            else:
                # Simple MSE for regression
                loss = np.mean((predictions - test_labels) ** 2)
        
        metrics = {'loss': loss, 'accuracy': accuracy}
        logger.info(f"Model evaluation: loss={loss:.4f}, accuracy={accuracy:.4f}")
        return metrics
    
    def save_model(self, filename: str = 'model_final'):
        """Save the global model to disk."""
        if self.framework == 'pytorch':
            path = os.path.join(self.output_dir, f'{filename}.pt')
        else:
            path = os.path.join(self.output_dir, f'{filename}.pkl')
        
        save_model(self.model, path, self.framework)
        logger.info(f"Model saved to {path}")
    
    def log_metrics(self, round_num: int, global_metrics: Dict[str, float], 
                   client_metrics: List[Dict[str, Any]], leakage_scores: List[float]):
        """
        Log metrics for current round.
        
        Args:
            round_num: Current round number
            global_metrics: Global model metrics
            client_metrics: List of client-specific metrics
            leakage_scores: List of leakage scores per client
        """
        for i, (client_metric, leakage) in enumerate(zip(client_metrics, leakage_scores)):
            metric_entry = {
                'round': round_num,
                'global_loss': global_metrics.get('loss', 0.0),
                'global_accuracy': global_metrics.get('accuracy', 0.0),
                'client_id': i,
                'client_loss': client_metric.get('loss', 0.0),
                'client_accuracy': client_metric.get('accuracy', 0.0),
                'leakage_score': leakage
            }
            self.metrics_history.append(metric_entry)
        
        logger.info(f"Round {round_num} metrics logged")
    
    def finalize(self):
        """Finalize training and save all outputs."""
        # Save metrics
        save_metrics(self.metrics_history, self.output_dir)
        logger.info(f"Metrics saved to {self.output_dir}")
        
        # Save model
        self.save_model()
        logger.info("Training finalized")

