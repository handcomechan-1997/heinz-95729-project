"""
Model module for the anime recommendation system.

This module contains various recommendation algorithms:
- Content-based filtering
- Collaborative filtering (SVD, NMF, KNN, Matrix Factorization)
- Association rules (FP-Growth)
"""

__all__ = [
    "content_based",
    "content_based_recommendation",
    "tensorflow_mf",
    "surprise_nmf",
    "fp_growth",
]
