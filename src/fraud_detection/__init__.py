"""Real-time fraud detection: synthetic data, causal features, cost-based
thresholding, real-time scoring and streaming simulation. Offline, no API key.
"""
from .data import generate_transactions
from .features import FEATURES, build_features
from .scorer import FraudScorer

__all__ = ["generate_transactions", "build_features", "FEATURES", "FraudScorer"]
__version__ = "1.0.0"
