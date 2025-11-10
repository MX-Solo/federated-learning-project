"""
Statistical metrics for assessing gradient leakage risk.

ETHICAL DISCLAIMER:
This module computes ONLY statistical indicators of potential vulnerability.
It does NOT perform actual data reconstruction or implement attack algorithms.
All metrics are designed for research and educational purposes to help
understand and mitigate privacy risks in federated learning.

WARNING: Executing actual data reconstruction attacks on private data without
explicit consent is illegal and unethical. This software is designed to
simulate and detect vulnerabilities, not to exploit them.
"""

import numpy as np
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


def compute_gradient_norm_distribution(gradients: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute gradient norm distribution statistics.
    
    Args:
        gradients: Dictionary of gradients
        
    Returns:
        Dictionary with norm statistics
    """
    norms = []
    for key, grad in gradients.items():
        if isinstance(grad, np.ndarray):
            norm = np.linalg.norm(grad)
        else:
            # PyTorch tensor
            norm = grad.norm().item()
        norms.append(norm)
    
    norms = np.array(norms)
    
    return {
        'mean_norm': float(np.mean(norms)),
        'std_norm': float(np.std(norms)),
        'min_norm': float(np.min(norms)),
        'max_norm': float(np.max(norms)),
        'median_norm': float(np.median(norms))
    }


def compute_top_k_magnitude(gradients: Dict[str, Any], k: int = 10) -> float:
    """
    Compute ratio of top-k gradient magnitudes.
    
    Args:
        gradients: Dictionary of gradients
        k: Number of top elements to consider
        
    Returns:
        Ratio of top-k magnitudes to total
    """
    all_values = []
    for key, grad in gradients.items():
        if isinstance(grad, np.ndarray):
            flat = grad.flatten()
        else:
            flat = grad.flatten().cpu().numpy()
        all_values.extend(flat.tolist())
    
    all_values = np.abs(np.array(all_values))
    sorted_values = np.sort(all_values)[::-1]
    
    top_k_sum = np.sum(sorted_values[:k])
    total_sum = np.sum(sorted_values)
    
    return float(top_k_sum / total_sum) if total_sum > 0 else 0.0


def compute_cosine_similarity(grad1: Dict[str, Any], grad2: Dict[str, Any]) -> float:
    """
    Compute cosine similarity between two gradient dictionaries.
    
    Args:
        grad1: First gradient dictionary
        grad2: Second gradient dictionary
        
    Returns:
        Cosine similarity score
    """
    vec1 = []
    vec2 = []
    
    for key in grad1.keys():
        if key in grad2:
            g1 = grad1[key]
            g2 = grad2[key]
            
            if isinstance(g1, np.ndarray):
                vec1.extend(g1.flatten().tolist())
            else:
                vec1.extend(g1.flatten().cpu().numpy().tolist())
            
            if isinstance(g2, np.ndarray):
                vec2.extend(g2.flatten().tolist())
            else:
                vec2.extend(g2.flatten().cpu().numpy().tolist())
    
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    
    if len(vec1) != len(vec2):
        return 0.0
    
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(dot_product / (norm1 * norm2))


def compute_gradient_entropy(gradients: Dict[str, Any]) -> float:
    """
    Compute entropy of gradient distribution (indicator of information content).
    
    Args:
        gradients: Dictionary of gradients
        
    Returns:
        Entropy value
    """
    all_values = []
    for key, grad in gradients.items():
        if isinstance(grad, np.ndarray):
            flat = grad.flatten()
        else:
            flat = grad.flatten().cpu().numpy()
        all_values.extend(flat.tolist())
    
    all_values = np.array(all_values)
    
    # Normalize to probabilities (histogram)
    hist, bins = np.histogram(all_values, bins=50)
    hist = hist.astype(float)
    hist = hist / (np.sum(hist) + 1e-10)  # Normalize
    
    # Compute entropy
    entropy = -np.sum(hist * np.log(hist + 1e-10))
    
    return float(entropy)


def compute_gradient_metrics(gradients: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute all gradient metrics.
    
    Args:
        gradients: Dictionary of gradients
        
    Returns:
        Dictionary with all computed metrics
    """
    metrics = {}
    
    # Norm distribution
    norm_stats = compute_gradient_norm_distribution(gradients)
    metrics.update(norm_stats)
    
    # Top-k magnitude
    metrics['top_k_ratio'] = compute_top_k_magnitude(gradients, k=10)
    
    # Entropy
    metrics['entropy'] = compute_gradient_entropy(gradients)
    
    return metrics


def compute_leakage_score(
    gradients: Dict[str, Any],
    reference_gradients: List[Dict[str, Any]] = None
) -> float:
    """
    Compute a leakage risk score (0-1) based on statistical indicators.
    
    This is a SIMULATION score only. Higher scores indicate higher statistical
    risk, but do NOT mean data can actually be reconstructed.
    
    Args:
        gradients: Current client gradients
        reference_gradients: Optional list of other clients' gradients for comparison
        
    Returns:
        Leakage risk score between 0 and 1
    """
    metrics = compute_gradient_metrics(gradients)
    
    # Compute score based on multiple factors
    score = 0.0
    
    # Factor 1: High norm concentration (top-k ratio)
    # Higher concentration = potentially more information
    score += metrics['top_k_ratio'] * 0.3
    
    # Factor 2: Low entropy (more structured = potentially more information)
    # Normalize entropy (typical range 0-10, we'll use 0-5 as baseline)
    normalized_entropy = min(metrics['entropy'] / 5.0, 1.0)
    score += (1.0 - normalized_entropy) * 0.3
    
    # Factor 3: High gradient magnitude (larger gradients = more signal)
    normalized_norm = min(metrics['mean_norm'] / 10.0, 1.0)  # Normalize
    score += normalized_norm * 0.2
    
    # Factor 4: Similarity to other clients (if available)
    if reference_gradients:
        similarities = []
        for ref_grad in reference_gradients:
            sim = compute_cosine_similarity(gradients, ref_grad)
            similarities.append(sim)
        
        avg_similarity = np.mean(similarities) if similarities else 0.0
        # High similarity might indicate shared patterns (risk indicator)
        score += avg_similarity * 0.2
    else:
        # Default moderate risk if no reference
        score += 0.1
    
    # Clamp to [0, 1]
    score = max(0.0, min(1.0, score))
    
    logger.debug(f"Leakage score computed: {score:.4f}")
    return float(score)

