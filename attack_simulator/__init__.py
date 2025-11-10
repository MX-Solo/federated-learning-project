"""
Attack simulator for federated learning (statistical analysis only).

ETHICAL DISCLAIMER:
This module performs ONLY statistical analysis of gradients/updates to assess
vulnerability. It does NOT perform actual data reconstruction. Use of this
software for malicious purposes or on private data without explicit consent
is strictly prohibited and may be illegal.
"""

from .simulator import AttackSimulator
from .metrics import compute_leakage_score, compute_gradient_metrics

__all__ = ['AttackSimulator', 'compute_leakage_score', 'compute_gradient_metrics']

