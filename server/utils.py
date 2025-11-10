"""
Utility functions for the server module.

ETHICAL DISCLAIMER:
This software is designed for research and educational purposes only.
All attack simulations are statistical in nature and do not perform actual
data reconstruction. Use of this software for malicious purposes or on
private data without explicit consent is strictly prohibited and may be illegal.
"""

import os
import logging
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np


def setup_logging(output_dir: str) -> logging.Logger:
    """Setup logging configuration."""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, 'server.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def save_model(model: Any, path: str, framework: str = 'pytorch'):
    """Save model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    if framework == 'pytorch':
        import torch
        torch.save(model.state_dict() if hasattr(model, 'state_dict') else model, path)
    else:
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(model, f)


def load_model(path: str, framework: str = 'pytorch'):
    """Load model from disk."""
    if framework == 'pytorch':
        import torch
        return torch.load(path)
    else:
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)


def save_metrics(metrics: List[Dict[str, Any]], output_dir: str):
    """Save metrics to CSV and JSON."""
    os.makedirs(output_dir, exist_ok=True)
    
    import pandas as pd
    
    # Save CSV
    df = pd.DataFrame(metrics)
    csv_path = os.path.join(output_dir, 'logs.csv')
    df.to_csv(csv_path, index=False)
    
    # Save JSON summary
    json_path = os.path.join(output_dir, 'leakage_report.json')
    with open(json_path, 'w') as f:
        json.dump(metrics, f, indent=2)


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    import random
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

