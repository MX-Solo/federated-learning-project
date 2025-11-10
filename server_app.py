#!/usr/bin/env python3
"""
Federated Learning Server Application
Run this in one terminal to start the server.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import argparse
import os
import sys
import json
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
import time

from server.server import FederatedServer
from server.utils import set_seed, setup_logging
from models.linreg_model import LinearRegressionModel
from models.pytorch_cnn import SimpleCNN
from attack_simulator.simulator import AttackSimulator

app = Flask(__name__)
CORS(app)

# Global variables
server = None
attack_simulator = None
client_updates = {}
client_metrics = {}
round_num = 0
num_clients_expected = 0
clients_connected = set()
training_in_progress = False
config = {}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [SERVER] - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@app.route('/register', methods=['POST'])
def register_client():
    """Register a new client."""
    data = request.json
    client_id = data.get('client_id')
    
    if client_id is None:
        return jsonify({'error': 'client_id required'}), 400
    
    clients_connected.add(client_id)
    logger.info(f"✅ Client {client_id} registered. Total clients: {len(clients_connected)}/{num_clients_expected}")
    
    return jsonify({
        'status': 'registered',
        'client_id': client_id,
        'total_clients': len(clients_connected),
        'expected_clients': num_clients_expected
    })


@app.route('/get_model', methods=['GET'])
def get_model():
    """Get current global model for a client."""
    client_id = request.args.get('client_id', type=int)
    
    if server is None:
        return jsonify({'error': 'Server not initialized'}), 500
    
    # Convert model to JSON-serializable format
    if config['framework'] == 'pytorch':
        import torch
        model_state = {}
        for key, param in server.model.named_parameters():
            model_state[key] = param.data.cpu().numpy().tolist()
    else:
        # sklearn model
        model_state = {
            'coef_': server.model.coef_.tolist(),
            'intercept_': server.model.intercept_
        }
    
    logger.info(f"📤 Sending model to client {client_id}")
    
    return jsonify({
        'model_state': model_state,
        'round': round_num,
        'framework': config['framework']
    })


@app.route('/submit_update', methods=['POST'])
def submit_update():
    """Receive update from a client."""
    global training_in_progress
    
    data = request.json
    client_id = data.get('client_id')
    update = data.get('update')
    metrics = data.get('metrics', {})
    is_malicious = data.get('is_malicious', False)
    attack_type = data.get('attack_type', 'unknown')
    
    if client_id is None or update is None:
        return jsonify({'error': 'client_id and update required'}), 400
    
    # Allow updates even if training_in_progress is False initially
    # The training loop will handle aggregation when all updates are received
    
    # Convert lists back to numpy arrays
    if 'weights' in update:
        import numpy as np
        weights = {}
        for key, value in update['weights'].items():
            weights[key] = np.array(value)
        update['weights'] = weights
    
    client_updates[client_id] = update
    client_metrics[client_id] = metrics
    
    if is_malicious:
        logger.warning(f"⚠️ MALICIOUS update received from client {client_id}!")
        logger.warning(f"⚠️ Attack type: {attack_type}")
        
        # Analyze malicious update
        if 'weights' in update:
            import numpy as np
            for key, value in update['weights'].items():
                norm = np.linalg.norm(value)
                logger.warning(f"⚠️ Client {client_id} - {key} norm: {norm:.4f}")
    else:
        logger.info(f"📥 Received update from client {client_id} ({len(client_updates)}/{num_clients_expected} received)")
    
    return jsonify({
        'status': 'received',
        'client_id': client_id,
        'updates_received': len(client_updates),
        'expected_updates': num_clients_expected,
        'is_malicious': is_malicious
    })


@app.route('/status', methods=['GET'])
def status():
    """Get server status."""
    return jsonify({
        'status': 'running',
        'round': round_num,
        'clients_connected': len(clients_connected),
        'expected_clients': num_clients_expected,
        'training_in_progress': training_in_progress,
        'updates_received': len(client_updates),
        'all_clients_connected': len(clients_connected) >= num_clients_expected
    })


@app.route('/start_round', methods=['POST'])
def start_round():
    """Start a new training round."""
    global training_in_progress, client_updates, client_metrics, round_num
    
    if len(clients_connected) < num_clients_expected:
        return jsonify({
            'error': f'Not all clients connected. {len(clients_connected)}/{num_clients_expected}'
        }), 400
    
    training_in_progress = True
    client_updates = {}
    client_metrics = {}
    round_num += 1
    
    logger.info(f"🚀 Starting round {round_num}")
    
    return jsonify({
        'status': 'round_started',
        'round': round_num
    })


@app.route('/aggregate', methods=['POST'])
def aggregate():
    """Aggregate client updates and update global model."""
    global training_in_progress, round_num
    
    if not training_in_progress:
        return jsonify({'error': 'Training not in progress'}), 400
    
    if len(client_updates) < num_clients_expected:
        return jsonify({
            'error': f'Not all updates received. {len(client_updates)}/{num_clients_expected}'
        }), 400
    
    # Convert updates to list
    updates_list = []
    for i in range(num_clients_expected):
        if i in client_updates:
            updates_list.append(client_updates[i])
    
    # Aggregate
    aggregated = server.aggregate(updates_list)
    server.update_model(aggregated)
    
    # Analyze for leakage if attack mode enabled
    leakage_scores = []
    if config.get('attack_mode', 'blocked') != 'blocked' and attack_simulator:
        for i, update in enumerate(updates_list):
            reference = [u for j, u in enumerate(updates_list) if j != i]
            analysis = attack_simulator.analyze_client_update(update, reference)
            leakage_scores.append(analysis['leakage_score'])
    else:
        leakage_scores = [0.0] * len(updates_list)
    
    # Evaluate (using first client's data if available)
    global_metrics = {'loss': 0.0, 'accuracy': 0.0}
    
    # Log metrics
    client_metrics_list = [client_metrics.get(i, {}) for i in range(num_clients_expected)]
    server.log_metrics(
        round_num=round_num,
        global_metrics=global_metrics,
        client_metrics=client_metrics_list,
        leakage_scores=leakage_scores
    )
    
    training_in_progress = False
    
    logger.info(f"✅ Round {round_num} completed. Loss: {global_metrics.get('loss', 0):.4f}")
    
    return jsonify({
        'status': 'aggregated',
        'round': round_num,
        'global_metrics': global_metrics,
        'leakage_scores': leakage_scores
    })


def run_training_loop():
    """Run federated training loop."""
    global round_num, training_in_progress
    
    # Wait for all clients to connect
    logger.info("⏳ Waiting for all clients to connect...")
    while len(clients_connected) < num_clients_expected:
        time.sleep(1)
    
    logger.info(f"✅ All {num_clients_expected} clients connected. Starting training...")
    
    while round_num < config.get('num_rounds', 10):
        # Start round
        round_num += 1
        training_in_progress = True
        client_updates.clear()
        client_metrics.clear()
        
        logger.info(f"\n{'='*80}")
        logger.info(f"🔄 Round {round_num}/{config.get('num_rounds', 10)}")
        logger.info(f"{'='*80}")
        logger.info("📤 Broadcasting model to all clients...")
        
        # Wait for updates from all clients
        max_wait = 300  # 5 minutes
        waited = 0
        while len(client_updates) < num_clients_expected and waited < max_wait:
            time.sleep(1)
            waited += 1
            if waited % 10 == 0:
                logger.info(f"⏳ Waiting for updates: {len(client_updates)}/{num_clients_expected} received...")
        
        if len(client_updates) < num_clients_expected:
            logger.warning(f"⚠️ Timeout waiting for updates. Received {len(client_updates)}/{num_clients_expected}")
            training_in_progress = False
            continue
        
        logger.info(f"✅ All {num_clients_expected} updates received. Aggregating...")
        
        # Aggregate - use actual client IDs from client_updates
        # Sort by client_id to ensure consistent ordering
        sorted_client_ids = sorted(client_updates.keys())
        updates_list = [client_updates[client_id] for client_id in sorted_client_ids]
        
        if len(updates_list) != num_clients_expected:
            logger.error(f"❌ Mismatch: expected {num_clients_expected} updates, got {len(updates_list)}")
            training_in_progress = False
            continue
        
        aggregated = server.aggregate(updates_list)
        server.update_model(aggregated)
        
        # Analyze leakage
        leakage_scores = []
        if config.get('attack_mode', 'blocked') != 'blocked' and attack_simulator:
            for i, update in enumerate(updates_list):
                reference = [u for j, u in enumerate(updates_list) if j != i]
                analysis = attack_simulator.analyze_client_update(update, reference)
                leakage_scores.append(analysis['leakage_score'])
        else:
            leakage_scores = [0.0] * len(updates_list)
        
        # Log - use actual client IDs
        # Map client IDs to indices for log_metrics (which expects sequential indices)
        client_metrics_list = [client_metrics.get(client_id, {}) for client_id in sorted_client_ids]
        global_metrics = {'loss': 0.0, 'accuracy': 0.0}
        
        # Create a mapping from actual client IDs to sequential indices for logging
        # log_metrics expects client_metrics to be indexed 0, 1, 2, ...
        # but we need to preserve actual client IDs in the output
        server.log_metrics(
            round_num=round_num,
            global_metrics=global_metrics,
            client_metrics=client_metrics_list,
            leakage_scores=leakage_scores
        )
        
        # Update the last entries with actual client IDs
        # The last num_clients_expected entries in metrics_history were just added
        for idx, client_id in enumerate(sorted_client_ids):
            if len(server.metrics_history) >= num_clients_expected:
                entry_idx = len(server.metrics_history) - num_clients_expected + idx
                if entry_idx < len(server.metrics_history):
                    server.metrics_history[entry_idx]['client_id'] = client_id
        
        training_in_progress = False
        
        logger.info(f"✅ Round {round_num} completed")
        
        time.sleep(2)  # Brief pause between rounds
    
    logger.info("✅ Training completed!")
    server.finalize()


def main():
    """Main server function."""
    global server, attack_simulator, num_clients_expected, config
    
    parser = argparse.ArgumentParser(description='Federated Learning Server')
    parser.add_argument('--algorithm', type=str, default='linreg', choices=['linreg', 'cnn'])
    parser.add_argument('--framework', type=str, default='sklearn', choices=['sklearn', 'pytorch'])
    parser.add_argument('--num_clients', type=int, default=4, help='Number of clients expected')
    parser.add_argument('--num_rounds', type=int, default=10)
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', type=str, default='./server_output')
    parser.add_argument('--attack_mode', type=str, default='blocked', choices=['simulate', 'detect_only', 'blocked'])
    parser.add_argument('--safe_mode', type=str, default='True', choices=['True', 'False', 'true', 'false'])
    
    args = parser.parse_args()
    
    config = vars(args)
    config['safe_mode'] = config['safe_mode'].lower() == 'true'
    num_clients_expected = args.num_clients
    
    # Set seed
    set_seed(args.seed)
    
    # Setup output
    os.makedirs(args.output_dir, exist_ok=True)
    setup_logging(args.output_dir)
    
    # Create model
    logger.info("Creating model...")
    if args.algorithm == 'linreg':
        model = LinearRegressionModel(n_features=10, seed=args.seed)
    else:
        model = SimpleCNN(input_size=784, num_classes=10, seed=args.seed)
    
    # Create server
    logger.info("Initializing server...")
    server = FederatedServer(
        initial_model=model,
        aggregation_strategy='fedavg',
        secure_agg='none',
        output_dir=args.output_dir,
        framework=args.framework
    )
    
    # Create attack simulator
    if args.attack_mode != 'blocked':
        attack_simulator = AttackSimulator(
            safe_mode=config['safe_mode'],
            attack_mode=args.attack_mode
        )
    
    logger.info("=" * 80)
    logger.info("🚀 Federated Learning Server Starting")
    logger.info("=" * 80)
    logger.info(f"Port: {args.port}")
    logger.info(f"Expected clients: {num_clients_expected}")
    logger.info(f"Algorithm: {args.algorithm}")
    logger.info(f"Framework: {args.framework}")
    logger.info(f"Rounds: {args.num_rounds}")
    logger.info("=" * 80)
    logger.info("Waiting for clients to connect...")
    
    # Start training loop in background
    training_thread = threading.Thread(target=run_training_loop, daemon=True)
    training_thread.start()
    
    # Run Flask app
    app.run(host='0.0.0.0', port=args.port, debug=False)


if __name__ == '__main__':
    main()

