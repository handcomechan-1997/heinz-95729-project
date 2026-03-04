"""
Collaborative Filtering with Surprise Library.

This module implements and evaluates three collaborative filtering algorithms
using the scikit-surprise library:
- SVD (Singular Value Decomposition)
- NMF (Non-negative Matrix Factorization)
- KNN (K-Nearest Neighbors)
"""

from typing import Dict, Any

import pandas as pd
from surprise import SVD, NMF, KNNBasic
from surprise import Dataset, Reader
from surprise.model_selection import cross_validate


def load_rating_data(
    rating_path: str = "data/rating.csv",
    sample_size: int = 1_000_000,
) -> Dataset:
    """
    Load and prepare rating data for Surprise library.

    Args:
        rating_path: Path to the rating CSV file.
        sample_size: Number of ratings to use.

    Returns:
        Surprise Dataset object.
    """
    ratings_df = pd.read_csv(rating_path)

    # Filter out missing ratings (-1)
    ratings_df = ratings_df[ratings_df["rating"] != -1]
    ratings_df = ratings_df.head(sample_size)

    # Create Surprise dataset
    reader = Reader(rating_scale=(1, 10))
    dataset = Dataset.load_from_df(
        ratings_df[["user_id", "anime_id", "rating"]], reader
    )

    return dataset


def evaluate_svd(
    dataset: Dataset,
    n_epochs: int = 50,
    cv_folds: int = 3,
) -> Dict[str, Any]:
    """
    Evaluate SVD algorithm with cross-validation.

    Args:
        dataset: Surprise Dataset object.
        n_epochs: Number of training epochs.
        cv_folds: Number of cross-validation folds.

    Returns:
        Dictionary containing evaluation results.
    """
    print("\n" + "=" * 50)
    print("Evaluating SVD (Singular Value Decomposition)")
    print("=" * 50)

    model = SVD(verbose=True, n_epochs=n_epochs)
    results = cross_validate(
        model, dataset,
        measures=["RMSE", "MAE"],
        cv=cv_folds,
        verbose=True,
    )

    return results


def evaluate_nmf(
    dataset: Dataset,
    n_epochs: int = 50,
    cv_folds: int = 3,
) -> Dict[str, Any]:
    """
    Evaluate NMF algorithm with cross-validation.

    Args:
        dataset: Surprise Dataset object.
        n_epochs: Number of training epochs.
        cv_folds: Number of cross-validation folds.

    Returns:
        Dictionary containing evaluation results.
    """
    print("\n" + "=" * 50)
    print("Evaluating NMF (Non-negative Matrix Factorization)")
    print("=" * 50)

    model = NMF(verbose=True, n_epochs=n_epochs)
    results = cross_validate(
        model, dataset,
        measures=["RMSE"],
        cv=cv_folds,
        verbose=True,
    )

    return results


def evaluate_knn(
    dataset: Dataset,
    cv_folds: int = 3,
) -> Dict[str, Any]:
    """
    Evaluate KNN algorithm with cross-validation.

    Args:
        dataset: Surprise Dataset object.
        cv_folds: Number of cross-validation folds.

    Returns:
        Dictionary containing evaluation results.
    """
    print("\n" + "=" * 50)
    print("Evaluating KNN (K-Nearest Neighbors)")
    print("=" * 50)

    model = KNNBasic()
    results = cross_validate(
        model, dataset,
        measures=["RMSE"],
        cv=cv_folds,
        verbose=True,
    )

    return results


def run_all_evaluations(
    rating_path: str = "data/rating.csv",
    sample_size: int = 1_000_000,
    n_epochs: int = 50,
    cv_folds: int = 3,
) -> Dict[str, Dict[str, Any]]:
    """
    Run all collaborative filtering evaluations.

    Args:
        rating_path: Path to the rating CSV file.
        sample_size: Number of ratings to use.
        n_epochs: Number of training epochs.
        cv_folds: Number of cross-validation folds.

    Returns:
        Dictionary mapping algorithm names to their results.
    """
    print("Loading data...")
    dataset = load_rating_data(rating_path, sample_size)

    results = {
        "SVD": evaluate_svd(dataset, n_epochs, cv_folds),
        "NMF": evaluate_nmf(dataset, n_epochs, cv_folds),
        "KNN": evaluate_knn(dataset, cv_folds),
    }

    print("\n" + "=" * 50)
    print("Evaluation Complete!")
    print("=" * 50)

    return results


if __name__ == "__main__":
    run_all_evaluations()
