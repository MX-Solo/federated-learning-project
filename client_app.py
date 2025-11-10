#!/usr/bin/env python3
"""
Federated Learning Client Application
Run this in separate terminals for each client.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import argparse
import requests
import time
import logging
import numpy as np
import json

from clients.client import Client
from clients.data_utils import generate_synthetic_linreg_data, load_mnist_data, split_data
from server.utils import set_seed

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [CLIENT %(name)s] - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FederatedClient:
    """Client for federated learning."""
    
    def __init__(self, client_id, server_url, local_data, framework='sklearn', use_dp=False, dp_sigma=1.0):
        """
        Initialize client.
        
        Args:
            client_id: Unique client ID
            server_url: Server URL (e.g., http://localhost:5000)
            local_data: Tuple of (X, y) local data
            framework: Framework used
            use_dp: Use differential privacy
            dp_sigma: DP noise sigma
        """
        self.client_id = client_id
        self.server_url = server_url
        self.framework = framework
        self.local_data = local_data
        
        # Create client
        self.client = Client(
            client_id=client_id,
            local_data=local_data,
            use_dp=use_dp,
            dp_sigma=dp_sigma,
            framework=framework,
            malicious=False
        )
        
        logger.info(f"Client {client_id} initialized with {len(local_data[0])} samples")
    
    def register(self):
        """Register with server."""
        try:
            response = requests.post(
                f'{self.server_url}/register',
                json={'client_id': self.client_id},
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            logger.info(f"✅ Registered with server: {data}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to register: {e}")
            return False
    
    def get_model(self):
        """Get global model from server."""
        try:
            response = requests.get(
                f'{self.server_url}/get_model',
                params={'client_id': self.client_id},
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            # Reconstruct model from state
            if self.framework == 'pytorch':
                from models.pytorch_cnn import SimpleCNN
                import torch
                model = SimpleCNN(input_size=784, num_classes=10)
                state_dict = {}
                for key, value in data['model_state'].items():
                    state_dict[key] = torch.from_numpy(np.array(value)).float()
                model.load_state_dict(state_dict)
            else:
                from models.linreg_model import LinearRegressionModel
                model = LinearRegressionModel(n_features=10)
                model.coef_ = np.array(data['model_state']['coef_'])
                model.intercept_ = data['model_state']['intercept_']
            
            logger.info(f"📥 Received model from server (round {data.get('round', 0)})")
            return model, data.get('round', 0)
        except Exception as e:
            logger.error(f"❌ Failed to get model: {e}")
            return None, 0
    
    def train_and_submit(self, model, local_epochs=1, batch_size=32, learning_rate=0.01):
        """Train locally and submit update."""
        logger.info(f"🔄 Starting local training...")
        
        # Train
        update = self.client.local_train(
            global_model=model,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            return_gradients=False
        )
        
        # Convert to JSON-serializable format
        if 'weights' in update:
            weights_json = {}
            for key, value in update['weights'].items():
                if isinstance(value, np.ndarray):
                    weights_json[key] = value.tolist()
                else:
                    weights_json[key] = value
            update['weights'] = weights_json
        
        # Submit to server
        try:
            response = requests.post(
                f'{self.server_url}/submit_update',
                json={
                    'client_id': self.client_id,
                    'update': update,
                    'metrics': update.get('metrics', {})
                },
                timeout=60
            )
            response.raise_for_status()
            logger.info(f"✅ Update submitted successfully")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to submit update: {e}")
            return False
    
    def run(self, num_rounds=10, local_epochs=1, batch_size=32, learning_rate=0.01):
        """Run client training loop."""
        logger.info("=" * 80)
        logger.info(f"🚀 Client {self.client_id} Starting")
        logger.info("=" * 80)
        
        # Register
        if not self.register():
            logger.error("Failed to register. Exiting.")
            return
        
        current_round = 0
        last_round_seen = -1
        
        logger.info("⏳ Waiting for training to start...")
        
        while current_round < num_rounds:
            # Wait a bit
            time.sleep(2)
            
            # Check server status
            try:
                response = requests.get(f'{self.server_url}/status', timeout=5)
                status = response.json()
                server_round = status.get('round', 0)
                
                # Check if new round started
                if server_round > last_round_seen and server_round <= num_rounds:
                    last_round_seen = server_round
                    current_round = server_round
                    
                    logger.info(f"\n{'='*80}")
                    logger.info(f"🔄 Round {current_round}/{num_rounds}")
                    logger.info(f"{'='*80}")
                    
                    # Get model (retry if needed)
                    model = None
                    retries = 3
                    for attempt in range(retries):
                        model, round_num = self.get_model()
                        if model is not None:
                            break
                        logger.warning(f"Failed to get model. Retry {attempt+1}/{retries}...")
                        time.sleep(2)
                    
                    if model is None:
                        logger.error("Failed to get model after retries. Skipping round.")
                        continue
                    
                    # Train and submit
                    success = self.train_and_submit(
                        model,
                        local_epochs=local_epochs,
                        batch_size=batch_size,
                        learning_rate=learning_rate
                    )
                    
                    if success:
                        logger.info(f"✅ Round {current_round} completed")
                    else:
                        logger.warning(f"⚠️ Round {current_round} submission failed")
                    
            except requests.exceptions.RequestException as e:
                logger.debug(f"Connection check: {e}")
                time.sleep(3)
            except Exception as e:
                logger.error(f"Error: {e}")
                time.sleep(3)
        
        logger.info("=" * 80)
        logger.info(f"✅ Client {self.client_id} Completed all rounds")
        logger.info("=" * 80)


def main():
    """Main client function."""
    parser = argparse.ArgumentParser(description='Federated Learning Client')
    parser.add_argument('--client_id', type=int, required=True, help='Client ID (0, 1, 2, ...)')
    parser.add_argument('--server_url', type=str, default='http://localhost:5000', help='Server URL')
    parser.add_argument('--algorithm', type=str, default='linreg', choices=['linreg', 'cnn'])
    parser.add_argument('--framework', type=str, default='sklearn', choices=['sklearn', 'pytorch'])
    parser.add_argument('--num_rounds', type=int, default=10)
    parser.add_argument('--local_epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=0.01)
    parser.add_argument('--use_dp', type=str, default='False', choices=['True', 'False', 'true', 'false'])
    parser.add_argument('--dp_sigma', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_seed', type=int, default=None, help='Seed for data generation (default: seed + client_id)')
    
    args = parser.parse_args()
    
    # Set seed
    data_seed = args.data_seed if args.data_seed is not None else args.seed + args.client_id
    set_seed(data_seed)
    
    # Prepare data
    logger.info("Preparing local data...")
    if args.algorithm == 'linreg':
        X, y = generate_synthetic_linreg_data(
            n_samples=100,
            n_features=10,
            noise_std=0.1,
            seed=data_seed
        )
    else:
        X, y = load_mnist_data(
            n_samples_per_client=100,
            seed=data_seed
        )
    
    # Create client
    client = FederatedClient(
        client_id=args.client_id,
        server_url=args.server_url,
        local_data=(X, y),
        framework=args.framework,
        use_dp=args.use_dp.lower() == 'true',
        dp_sigma=args.dp_sigma
    )
    
    # Run
    client.run(
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )


if __name__ == '__main__':
    main()

