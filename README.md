# Federated Learning Simulation Project

A complete and modular package for simulating Federated Learning locally and in a distributed manner.

## ⚠️ Ethical Disclaimer

**This software is designed for research and educational purposes only.**

- The attack simulator performs only statistical analysis and does NOT reconstruct data
- Using this software to attack real systems without authorization is **ILLEGAL**
- Only use with synthetic data or with explicit consent

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Local Execution (Simulation)

For quick execution on a single machine:

```bash
python run.py --algorithm linreg --framework sklearn --num_clients 3 --num_rounds 10 --output_dir ./output
```

**Important Parameters:**
- `--algorithm`: `linreg` or `cnn`
- `--framework`: `sklearn` or `pytorch`
- `--num_clients`: Number of clients
- `--num_rounds`: Number of federated learning rounds
- `--use_dp`: `True` to enable Differential Privacy
- `--dp_sigma`: DP noise value (e.g., `1.0`)
- `--secure_agg`: `none`, `simulated`, or `pysyft`
- `--attack_mode`: `blocked`, `detect_only`, or `simulate`
- `--safe_mode`: `True` (required for attack_mode)
- `--output_dir`: Output directory path

**Example with DP and Secure Aggregation:**
```bash
python run.py --algorithm linreg --framework sklearn --num_clients 5 --use_dp True --dp_sigma 1.0 --secure_agg simulated --num_rounds 10
```

---

### 2. Distributed Execution

For execution with multiple terminals (one server + multiple clients):

#### Step 1: Start Server

```bash
python server_app.py --num_clients 4 --num_rounds 10 --port 5000
```

**Server Parameters:**
- `--num_clients`: Expected number of clients
- `--num_rounds`: Number of rounds
- `--port`: Server port (default: 5000)
- `--algorithm`: `linreg` or `cnn`
- `--framework`: `sklearn` or `pytorch`
- `--attack_mode`: For leakage analysis
- `--output_dir`: Output directory path

#### Step 2: Start Normal Clients

In separate terminals:

```bash
# Client 0
python client_app.py --client_id 0 --server_url http://localhost:5000

# Client 1
python client_app.py --client_id 1 --server_url http://localhost:5000

# Client 2
python client_app.py --client_id 2 --server_url http://localhost:5000

# Client 3
python client_app.py --client_id 3 --server_url http://localhost:5000
```

**Client Parameters:**
- `--client_id`: Unique client identifier
- `--server_url`: Server address
- `--algorithm`: `linreg` or `cnn`
- `--framework`: `sklearn` or `pytorch`
- `--num_rounds`: Number of rounds
- `--local_epochs`: Number of local epochs
- `--batch_size`: Batch size
- `--learning_rate`: Learning rate
- `--use_dp`: `True` for DP
- `--dp_sigma`: DP noise value

---

### 3. Malicious Client

To perform actual attacks:

```bash
python malicious_client_app.py --client_id 0 --attack_type gradient_scaling --attack_strength 2.0
```

**Attack Types:**
- `gradient_scaling`: Scale up gradients (requires `--attack_strength` parameter)
- `sign_flip`: Flip gradient signs
- `model_poisoning`: Replace with random values (requires `--attack_strength` parameter)
- `backdoor`: Add hidden noise (requires `--attack_strength` parameter)

**Examples:**
```bash
# Gradient Scaling (strong)
python malicious_client_app.py --client_id 0 --attack_type gradient_scaling --attack_strength 5.0

# Sign Flip
python malicious_client_app.py --client_id 0 --attack_type sign_flip

# Model Poisoning
python malicious_client_app.py --client_id 0 --attack_type model_poisoning --attack_strength 2.0

# Backdoor
python malicious_client_app.py --client_id 0 --attack_type backdoor --attack_strength 0.3
```

**Note:** The malicious client must be one of the registered clients in the server.

---

## Project Structure

```
federated_project/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── requirements.txt          # Dependencies
├── config.yml                 # Default configuration
│
├── run.py                   # Local execution
├── server_app.py            # Distributed server
├── client_app.py            # Normal client
├── malicious_client_app.py  # Malicious client
│
├── server/                  # Server module
│   ├── server.py
│   ├── aggregation.py
│   └── utils.py
│
├── clients/                 # Client module
│   ├── client.py
│   ├── data_utils.py
│   └── dp.py
│
├── models/                  # Models
│   ├── linreg_model.py
│   └── pytorch_cnn.py
│
├── attack_simulator/        # Attack simulator (statistical)
│   ├── simulator.py
│   └── metrics.py
│
└── tests/                   # Tests
    └── test_basic_flow.py
```

---

## Complete Example: Distributed Execution with Attack

### Terminal 1 - Server:
```bash
python server_app.py --num_clients 4 --num_rounds 10 --port 5000
```

### Terminal 2 - Normal Client 1:
```bash
python client_app.py --client_id 1 --server_url http://localhost:5000
```

### Terminal 3 - Normal Client 2:
```bash
python client_app.py --client_id 2 --server_url http://localhost:5000
```

### Terminal 4 - Normal Client 3:
```bash
python client_app.py --client_id 3 --server_url http://localhost:5000
```

### Terminal 5 - Malicious Client:
```bash
python malicious_client_app.py --client_id 0 --attack_type gradient_scaling --attack_strength 3.0
```

---

## Outputs

### Local Execution (`run.py`):
- `output_dir/logs.csv`: Complete logs
- `output_dir/model_final.pkl` or `.pt`: Final model
- `output_dir/leakage_report.json`: Leakage scores report

### Distributed Execution (`server_app.py`):
- `server_output/logs.csv`: Complete logs
- `server_output/model_final.pkl` or `.pt`: Final model
- `server_output/leakage_report.json`: Leakage scores report
- `server_output/server.log`: Server log

---

## Testing

```bash
pytest tests/test_basic_flow.py -v
```

Or:

```bash
python tests/test_basic_flow.py
```

---

## Important Notes

1. **Execution Order**: Start the server first, then start clients
2. **Client IDs**: Must be unique and match `--num_clients`
3. **Port**: If port 5000 is busy, use `--port 5001`
4. **Server Address**: If server is on another machine, change IP: `--server_url http://192.168.1.100:5000`
5. **Seed**: Use the same seed for reproducibility

---

## Defense Against Attacks

For defense, you can use:
- **Differential Privacy**: `--use_dp True --dp_sigma 1.0`
- **Secure Aggregation**: `--secure_agg simulated`

---

## Limitations

- PySyft is optional (uses `simulated` if not installed)
- MNIST is downloaded on first run
- Designed for CPU (GPU optional)
- Models are simple for clarity and speed

---

## License

MIT License - see `LICENSE` file.

---

## Support

For questions:
1. Check the documentation above
2. Review code and docstrings
3. Run the tests

---

**Remember**: This software is for research and education. Always use it ethically.
