#!/usr/bin/env python3
"""
Malicious Federated Learning Client Application
This client performs actual attacks (gradient scaling, model poisoning, etc.)

ETHICAL DISCLAIMER:
================================================================================
THIS CLIENT PERFORMS SIMULATED ATTACKS FOR RESEARCH AND EDUCATIONAL PURPOSES.

WARNING: This client is designed to demonstrate security vulnerabilities in
federated learning systems. It should ONLY be used:
- In controlled research environments
- With synthetic or consented data
- For educational purposes
- With proper ethical oversight

DO NOT use this to attack real federated learning systems without explicit
authorization. Unauthorized attacks are ILLEGAL and UNETHICAL.
================================================================================
"""

import argparse
import requests
import time
import logging
import numpy as np
import json

from clients.client import Client
from clients.data_utils import generate_synthetic_linreg_data, load_mnist_data
from server.utils import set_seed

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [MALICIOUS CLIENT %(name)s] - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MaliciousFederatedClient:
    """Malicious client that performs attacks."""
    
    def __init__(self, client_id, server_url, local_data, framework='sklearn', attack_type='gradient_scaling', attack_strength=2.0):
        """
        Initialize malicious client.
        
        Args:
            client_id: Unique client ID
            server_url: Server URL
            local_data: Tuple of (X, y) local data
            framework: Framework used
            attack_type: Type of attack ('gradient_scaling', 'model_poisoning', 'sign_flip')
            attack_strength: Strength of attack (multiplier for scaling attacks)
        """
        self.client_id = client_id
        self.server_url = server_url
        self.framework = framework
        self.local_data = local_data
        self.attack_type = attack_type
        self.attack_strength = attack_strength
        
        # Create normal client first (without malicious flag to avoid double scaling)
        self.client = Client(
            client_id=client_id,
            local_data=local_data,
            use_dp=False,
            framework=framework,
            malicious=False  # We'll apply attack manually in apply_attack()
        )
        
        logger.warning(f"⚠️ MALICIOUS CLIENT {client_id} initialized")
        logger.warning(f"⚠️ Attack type: {attack_type}")
        logger.warning(f"⚠️ Attack strength: {attack_strength}")
    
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
            logger.warning(f"⚠️ MALICIOUS CLIENT {self.client_id} registered with server")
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
            
            # Reconstruct model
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
    
    def apply_attack(self, update):
        """
        Apply malicious attack to the update.
        
        Args:
            update: Normal client update
            
        Returns:
            Malicious update
        """
        logger.warning(f"🔥 APPLYING ATTACK: {self.attack_type}")
        
        if self.attack_type == 'gradient_scaling':
            # Scale up gradients/weights to disrupt training
            if 'weights' in update:
                for key in update['weights']:
                    update['weights'][key] = update['weights'][key] * self.attack_strength
                    logger.warning(f"  → Scaled {key} by {self.attack_strength}x")
            elif 'gradients' in update:
                for key in update['gradients']:
                    update['gradients'][key] = update['gradients'][key] * self.attack_strength
                    logger.warning(f"  → Scaled {key} by {self.attack_strength}x")
        
        elif self.attack_type == 'sign_flip':
            # Flip signs of gradients/weights
            if 'weights' in update:
                for key in update['weights']:
                    update['weights'][key] = -update['weights'][key]
                    logger.warning(f"  → Flipped signs of {key}")
            elif 'gradients' in update:
                for key in update['gradients']:
                    update['gradients'][key] = -update['gradients'][key]
                    logger.warning(f"  → Flipped signs of {key}")
        
        elif self.attack_type == 'model_poisoning':
            # Replace with random weights
            if 'weights' in update:
                for key in update['weights']:
                    shape = update['weights'][key].shape
                    update['weights'][key] = np.random.randn(*shape) * self.attack_strength
                    logger.warning(f"  → Replaced {key} with random noise")
            elif 'gradients' in update:
                for key in update['gradients']:
                    shape = update['gradients'][key].shape
                    update['gradients'][key] = np.random.randn(*shape) * self.attack_strength
                    logger.warning(f"  → Replaced {key} with random noise")
        
        elif self.attack_type == 'backdoor':
            # Subtle backdoor attack (small perturbation)
            if 'weights' in update:
                for key in update['weights']:
                    noise = np.random.randn(*update['weights'][key].shape) * 0.1 * self.attack_strength
                    update['weights'][key] = update['weights'][key] + noise
                    logger.warning(f"  → Added backdoor noise to {key}")
            elif 'gradients' in update:
                for key in update['gradients']:
                    noise = np.random.randn(*update['gradients'][key].shape) * 0.1 * self.attack_strength
                    update['gradients'][key] = update['gradients'][key] + noise
                    logger.warning(f"  → Added backdoor noise to {key}")
        
        logger.warning(f"🔥 Attack applied successfully")
        return update
    
    def train_and_submit(self, model, local_epochs=1, batch_size=32, learning_rate=0.01):
        """Train locally, apply attack, and submit malicious update."""
        logger.warning(f"🔄 Starting local training (MALICIOUS MODE)...")
        
        # Train normally first
        update = self.client.local_train(
            global_model=model,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            return_gradients=False
        )
        
        # Apply attack
        update = self.apply_attack(update)
        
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
                    'metrics': update.get('metrics', {}),
                    'is_malicious': True,
                    'attack_type': self.attack_type
                },
                timeout=60
            )
            response.raise_for_status()
            logger.warning(f"🔥 MALICIOUS update submitted successfully")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to submit update: {e}")
            return False
    
    def run(self, num_rounds=10, local_epochs=1, batch_size=32, learning_rate=0.01):
        """Run malicious client training loop."""
        logger.warning("=" * 80)
        logger.warning(f"🔥 MALICIOUS CLIENT {self.client_id} STARTING")
        logger.warning("=" * 80)
        logger.warning(f"⚠️  This client will perform attacks: {self.attack_type}")
        logger.warning(f"⚠️  Attack strength: {self.attack_strength}")
        logger.warning("=" * 80)
        
        # Register
        if not self.register():
            logger.error("Failed to register. Exiting.")
            return
        
        current_round = 0
        last_round_seen = -1
        
        logger.warning("⏳ Waiting for training to start...")
        
        while current_round < num_rounds:
            time.sleep(2)
            
            try:
                response = requests.get(f'{self.server_url}/status', timeout=5)
                status = response.json()
                server_round = status.get('round', 0)
                
                if server_round > last_round_seen and server_round <= num_rounds:
                    last_round_seen = server_round
                    current_round = server_round
                    
                    logger.warning(f"\n{'='*80}")
                    logger.warning(f"🔥 ROUND {current_round}/{num_rounds} - ATTACK MODE")
                    logger.warning(f"{'='*80}")
                    
                    # Get model
                    model = None
                    retries = 3
                    for attempt in range(retries):
                        model, round_num = self.get_model()
                        if model is not None:
                            break
                        logger.warning(f"Retry {attempt+1}/{retries}...")
                        time.sleep(2)
                    
                    if model is None:
                        logger.error("Failed to get model. Skipping round.")
                        continue
                    
                    # Train, attack, and submit
                    success = self.train_and_submit(
                        model,
                        local_epochs=local_epochs,
                        batch_size=batch_size,
                        learning_rate=learning_rate
                    )
                    
                    if success:
                        logger.warning(f"🔥 Round {current_round} attack completed")
                    else:
                        logger.error(f"❌ Round {current_round} attack failed")
                    
            except requests.exceptions.RequestException as e:
                logger.debug(f"Connection check: {e}")
                time.sleep(3)
            except Exception as e:
                logger.error(f"Error: {e}")
                time.sleep(3)
        
        logger.warning("=" * 80)
        logger.warning(f"🔥 MALICIOUS CLIENT {self.client_id} COMPLETED")
        logger.warning("=" * 80)


def main():
    """Main malicious client function."""
    parser = argparse.ArgumentParser(description='Malicious Federated Learning Client')
    parser.add_argument('--client_id', type=int, required=True, help='Client ID')
    parser.add_argument('--server_url', type=str, default='http://localhost:5000')
    parser.add_argument('--algorithm', type=str, default='linreg', choices=['linreg', 'cnn'])
    parser.add_argument('--framework', type=str, default='sklearn', choices=['sklearn', 'pytorch'])
    parser.add_argument('--attack_type', type=str, default='gradient_scaling',
                       choices=['gradient_scaling', 'sign_flip', 'model_poisoning', 'backdoor'],
                       help='Type of attack to perform')
    parser.add_argument('--attack_strength', type=float, default=2.0,
                       help='Strength of attack (multiplier for scaling attacks)')
    parser.add_argument('--num_rounds', type=int, default=10)
    parser.add_argument('--local_epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_seed', type=int, default=None)
    
    args = parser.parse_args()
    
    # Set seed
    data_seed = args.data_seed if args.data_seed is not None else args.seed + args.client_id
    set_seed(data_seed)
    
    # Prepare data
    logger.warning("Preparing local data...")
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
    
    # Create malicious client
    client = MaliciousFederatedClient(
        client_id=args.client_id,
        server_url=args.server_url,
        local_data=(X, y),
        framework=args.framework,
        attack_type=args.attack_type,
        attack_strength=args.attack_strength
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

