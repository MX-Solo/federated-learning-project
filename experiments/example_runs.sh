#!/bin/bash
# Example run scripts for federated learning simulation
# 
# ETHICAL DISCLAIMER:
# This software is designed for research and educational purposes only.
# All attack simulations are statistical in nature and do not perform actual
# data reconstruction. Use of this software for malicious purposes or on
# private data without explicit consent is strictly prohibited and may be illegal.

echo "=========================================="
echo "Federated Learning Simulation Examples"
echo "=========================================="

# Example 1: Quick Linear Regression
echo ""
echo "Example 1: Quick Linear Regression (3 clients, 1 round)"
echo "--------------------------------------------------------"
python run.py \
    --algorithm linreg \
    --framework sklearn \
    --num_clients 3 \
    --num_rounds 1 \
    --local_epochs 1 \
    --batch_size 32 \
    --output_dir ./out_linreg \
    --seed 42

# Example 2: CNN with DP and Secure Aggregation
echo ""
echo "Example 2: CNN with Differential Privacy and Secure Aggregation"
echo "--------------------------------------------------------"
python run.py \
    --algorithm cnn \
    --framework pytorch \
    --num_clients 5 \
    --num_rounds 5 \
    --local_epochs 1 \
    --batch_size 64 \
    --use_dp True \
    --dp_sigma 1.0 \
    --secure_agg simulated \
    --safe_mode True \
    --output_dir ./out_cnn_dp \
    --seed 42

# Example 3: With Attack Simulation (Safe Mode)
echo ""
echo "Example 3: Linear Regression with Attack Simulation (Safe Mode)"
echo "--------------------------------------------------------"
python run.py \
    --algorithm linreg \
    --framework sklearn \
    --num_clients 3 \
    --num_rounds 5 \
    --local_epochs 1 \
    --batch_size 32 \
    --attack_mode simulate \
    --safe_mode True \
    --malicious_mode simulated \
    --output_dir ./out_with_attack \
    --seed 42

echo ""
echo "=========================================="
echo "All examples completed!"
echo "=========================================="
echo ""
echo "Check output directories for results:"
echo "  - ./out_linreg"
echo "  - ./out_cnn_dp"
echo "  - ./out_with_attack"
echo ""

