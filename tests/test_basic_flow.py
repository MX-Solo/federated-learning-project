"""
Basic smoke test for federated learning simulation.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import os
import sys
import pytest
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from server.server import FederatedServer
from server.utils import set_seed
from clients.client import Client
from clients.data_utils import generate_synthetic_linreg_data, split_data
from models.linreg_model import LinearRegressionModel
from attack_simulator.simulator import AttackSimulator


def test_basic_federated_flow():
    """Test basic federated learning flow with 3 clients and linreg."""
    # Set seed for reproducibility
    set_seed(42)
    
    # Setup
    output_dir = './test_output'
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # Generate synthetic data: y = 2x + noise
    X, y = generate_synthetic_linreg_data(
        n_samples=300,
        n_features=10,
        noise_std=0.1,
        seed=42
    )
    
    # Split data among 3 clients
    client_data = split_data(X, y, n_clients=3, split_type='iid', seed=42)
    
    # Create model
    model = LinearRegressionModel(n_features=10, seed=42)
    
    # Create server
    server = FederatedServer(
        initial_model=model,
        aggregation_strategy='fedavg',
        secure_agg='none',
        output_dir=output_dir,
        framework='sklearn'
    )
    
    # Create clients
    clients = []
    for i in range(3):
        client = Client(
            client_id=i,
            local_data=client_data[i],
            use_dp=False,
            framework='sklearn',
            malicious=False
        )
        clients.append(client)
    
    # Create attack simulator
    attack_simulator = AttackSimulator(safe_mode=True, attack_mode='detect_only')
    
    # Run one federated round
    global_model = server.broadcast_model()
    
    client_updates = []
    client_metrics = []
    
    for client in clients:
        update = client.local_train(
            global_model=global_model,
            local_epochs=1,
            batch_size=32,
            learning_rate=0.01,
            return_gradients=False
        )
        client_updates.append(update)
        client_metrics.append(update.get('metrics', {}))
    
    # Analyze for leakage
    leakage_scores = []
    for i, update in enumerate(client_updates):
        reference = [u for j, u in enumerate(client_updates) if j != i]
        analysis = attack_simulator.analyze_client_update(update, reference)
        leakage_scores.append(analysis['leakage_score'])
    
    # Aggregate
    aggregated = server.aggregate(client_updates)
    server.update_model(aggregated)
    
    # Evaluate
    test_X, test_y = client_data[0]
    global_metrics = server.evaluate(test_X, test_y)
    
    # Log metrics
    server.log_metrics(
        round_num=1,
        global_metrics=global_metrics,
        client_metrics=client_metrics,
        leakage_scores=leakage_scores
    )
    
    # Finalize
    server.finalize()
    
    # Assertions
    assert os.path.exists(os.path.join(output_dir, 'logs.csv')), "logs.csv should be created"
    assert os.path.exists(os.path.join(output_dir, 'model_final.pkl')), "model_final.pkl should be created"
    assert os.path.exists(os.path.join(output_dir, 'leakage_report.json')), "leakage_report.json should be created"
    
    # Check that metrics are reasonable
    assert 'loss' in global_metrics, "Global metrics should contain loss"
    assert isinstance(global_metrics['loss'], (int, float)), "Loss should be numeric"
    
    # Check leakage scores
    assert len(leakage_scores) == 3, "Should have 3 leakage scores"
    assert all(0 <= score <= 1 for score in leakage_scores), "Leakage scores should be in [0, 1]"
    
    print("✓ Basic federated flow test passed!")


if __name__ == '__main__':
    test_basic_federated_flow()

