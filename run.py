#!/usr/bin/env python3
"""
Federated Learning Simulation - CLI Entrypoint

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import argparse
import os
import sys
import yaml
import logging
from pathlib import Path

from server.server import FederatedServer
from server.utils import set_seed, setup_logging
from clients.client import Client
from clients.data_utils import generate_synthetic_linreg_data, load_mnist_data, split_data
from models.linreg_model import LinearRegressionModel
from models.pytorch_cnn import SimpleCNN
from attack_simulator.simulator import AttackSimulator

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def create_model(algorithm: str, framework: str, seed: int, **kwargs):
    """Create model based on algorithm and framework."""
    if algorithm == 'linreg':
        n_features = kwargs.get('n_features', 10)
        model = LinearRegressionModel(n_features=n_features, seed=seed)
    elif algorithm == 'cnn':
        input_size = kwargs.get('input_size', 784)
        num_classes = kwargs.get('num_classes', 10)
        model = SimpleCNN(input_size=input_size, num_classes=num_classes, seed=seed)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    return model


def prepare_data(algorithm: str, num_clients: int, seed: int):
    """Prepare data for federated learning."""
    if algorithm == 'linreg':
        # Generate synthetic data
        X, y = generate_synthetic_linreg_data(
            n_samples=num_clients * 100,
            n_features=10,
            noise_std=0.1,
            seed=seed
        )
        client_data = split_data(X, y, num_clients, split_type='iid', seed=seed)
    elif algorithm == 'cnn':
        # Load MNIST data
        X, y = load_mnist_data(n_samples_per_client=100, seed=seed)
        # Repeat for multiple clients (simplified)
        client_data = []
        for i in range(num_clients):
            X_client, y_client = load_mnist_data(
                n_samples_per_client=100,
                seed=seed + i
            )
            client_data.append((X_client, y_client))
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    return client_data


def main():
    """Main entry point for federated learning simulation."""
    parser = argparse.ArgumentParser(
        description='Federated Learning Simulation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Algorithm and framework
    parser.add_argument('--algorithm', type=str, default='linreg',
                       choices=['linreg', 'cnn'],
                       help='Algorithm to use')
    parser.add_argument('--framework', type=str, default='sklearn',
                       choices=['sklearn', 'pytorch'],
                       help='Framework to use')
    
    # Training parameters
    parser.add_argument('--num_clients', type=int, default=3,
                       help='Number of clients')
    parser.add_argument('--num_rounds', type=int, default=10,
                       help='Number of federated rounds')
    parser.add_argument('--local_epochs', type=int, default=1,
                       help='Number of local training epochs per client')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for local training')
    parser.add_argument('--learning_rate', type=float, default=0.01,
                       help='Learning rate')
    
    # Privacy and security
    parser.add_argument('--use_dp', type=str, default='False',
                       choices=['True', 'False', 'true', 'false'],
                       help='Use differential privacy (True/False)')
    parser.add_argument('--dp_sigma', type=float, default=1.0,
                       help='DP noise standard deviation')
    parser.add_argument('--secure_agg', type=str, default='none',
                       choices=['none', 'simulated', 'pysyft'],
                       help='Secure aggregation method')
    
    # Attack simulation
    parser.add_argument('--malicious_mode', type=str, default='none',
                       choices=['none', 'simulated'],
                       help='Malicious client mode')
    parser.add_argument('--attack_mode', type=str, default='blocked',
                       choices=['simulate', 'detect_only', 'blocked'],
                       help='Attack simulation mode')
    parser.add_argument('--safe_mode', type=str, default='True',
                       choices=['True', 'False', 'true', 'false'],
                       help='Safe mode (required for attack simulation) (True/False)')
    
    # Other
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--output_dir', type=str, default='./output',
                       help='Output directory')
    parser.add_argument('--config', type=str, default='config.yml',
                       help='Configuration file path')
    
    args = parser.parse_args()
    
    # Load config file and override with CLI args
    config = load_config(args.config)
    for key, value in vars(args).items():
        if value is not None:
            config[key] = value
    
    # Convert string booleans to actual booleans
    if 'use_dp' in config:
        config['use_dp'] = config['use_dp'].lower() == 'true'
    if 'safe_mode' in config:
        config['safe_mode'] = config['safe_mode'].lower() == 'true'
    
    # Set seed
    set_seed(config['seed'])
    
    # Setup output directory
    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # Setup logging
    setup_logging(config['output_dir'])
    logger.info("=" * 80)
    logger.info("Federated Learning Simulation Starting")
    logger.info("=" * 80)
    logger.info(f"Configuration: {config}")
    
    # Validate safe_mode
    if config['attack_mode'] != 'blocked' and not config['safe_mode']:
        logger.error("safe_mode must be True to allow attack simulation")
        sys.exit(1)
    
    # Prepare data
    logger.info("Preparing data...")
    client_data = prepare_data(
        config['algorithm'],
        config['num_clients'],
        config['seed']
    )
    
    # Create model
    logger.info("Creating model...")
    if config['algorithm'] == 'linreg':
        model = create_model(
            config['algorithm'],
            config['framework'],
            config['seed'],
            n_features=10
        )
    else:
        model = create_model(
            config['algorithm'],
            config['framework'],
            config['seed'],
            input_size=784,
            num_classes=10
        )
    
    # Create server
    logger.info("Initializing server...")
    server = FederatedServer(
        initial_model=model,
        aggregation_strategy='fedavg',
        secure_agg=config['secure_agg'],
        output_dir=config['output_dir'],
        framework=config['framework']
    )
    
    # Create clients
    logger.info("Initializing clients...")
    clients = []
    for i in range(config['num_clients']):
        malicious = (config['malicious_mode'] == 'simulated' and i == 0)  # First client malicious
        client = Client(
            client_id=i,
            local_data=client_data[i],
            use_dp=config['use_dp'],
            dp_sigma=config['dp_sigma'],
            framework=config['framework'],
            malicious=malicious
        )
        clients.append(client)
    
    # Create attack simulator
    attack_simulator = AttackSimulator(
        safe_mode=config['safe_mode'],
        attack_mode=config['attack_mode']
    )
    
    # Federated training loop
    logger.info("Starting federated training...")
    for round_num in range(config['num_rounds']):
        logger.info(f"\n{'='*80}")
        logger.info(f"Round {round_num + 1}/{config['num_rounds']}")
        logger.info(f"{'='*80}")
        
        # Broadcast model
        global_model = server.broadcast_model()
        
        # Collect updates from clients
        client_updates = []
        client_metrics = []
        
        for client in clients:
            update = client.local_train(
                global_model=global_model,
                local_epochs=config['local_epochs'],
                batch_size=config['batch_size'],
                learning_rate=config['learning_rate'],
                return_gradients=False
            )
            client_updates.append(update)
            client_metrics.append(update.get('metrics', {}))
        
        # Analyze for leakage (if attack mode enabled)
        leakage_scores = []
        if config['attack_mode'] != 'blocked':
            for i, update in enumerate(client_updates):
                reference = [u for j, u in enumerate(client_updates) if j != i]
                analysis = attack_simulator.analyze_client_update(update, reference)
                leakage_scores.append(analysis['leakage_score'])
        else:
            leakage_scores = [0.0] * len(clients)
        
        # Aggregate updates
        aggregated = server.aggregate(client_updates)
        server.update_model(aggregated)
        
        # Evaluate global model
        # For simplicity, use first client's data for evaluation
        test_X, test_y = client_data[0]
        global_metrics = server.evaluate(test_X, test_y)
        
        # Log metrics
        server.log_metrics(
            round_num=round_num + 1,
            global_metrics=global_metrics,
            client_metrics=client_metrics,
            leakage_scores=leakage_scores
        )
        
        logger.info(f"Round {round_num + 1} completed: "
                   f"global_loss={global_metrics['loss']:.4f}, "
                   f"global_accuracy={global_metrics['accuracy']:.4f}")
    
    # Finalize
    logger.info("\nFinalizing training...")
    server.finalize()
    
    logger.info("=" * 80)
    logger.info("Federated Learning Simulation Completed")
    logger.info("=" * 80)
    logger.info(f"Results saved to: {config['output_dir']}")


if __name__ == '__main__':
    main()

