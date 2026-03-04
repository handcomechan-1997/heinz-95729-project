"""
FP-Growth Association Rule Mining.

This module uses the FP-Growth algorithm to discover association rules
between anime that users tend to like together.

Output:
    - ruleBase.pkl: Dictionary of association rules
"""

import pickle
from typing import Dict, List, Tuple, FrozenSet

import numpy as np
import pyfpgrowth


def load_rating_matrix(
    file_path: str = "../data/rating_matrix_reduce_anime30.npy",
    num_users: int = 100,
) -> np.ndarray:
    """
    Load and optionally truncate the rating matrix.

    Args:
        file_path: Path to the rating matrix numpy file.
        num_users: Number of users to include.

    Returns:
        Truncated rating matrix.
    """
    rating_matrix = np.load(file_path)
    return rating_matrix[:num_users]


def convert_to_transactions(
    rating_matrix: np.ndarray,
    min_rating: int = 8,
) -> List[List[int]]:
    """
    Convert rating matrix to transaction format for FP-Growth.

    Each transaction contains the indices of anime that a user liked
    (rated >= min_rating).

    Args:
        rating_matrix: User-item rating matrix.
        min_rating: Minimum rating to consider as "liked".

    Returns:
        List of transactions (each transaction is a list of anime indices).
    """
    num_users, num_items = rating_matrix.shape
    transactions = []

    for user_idx in range(num_users):
        liked_items = []
        for item_idx in range(num_items):
            if rating_matrix[user_idx][item_idx] >= min_rating:
                liked_items.append(item_idx)
        transactions.append(liked_items)

    return transactions


def mine_association_rules(
    transactions: List[List[int]],
    min_support: int = 3,
    min_confidence: float = 0.85,
) -> Dict[Tuple[int, ...], FrozenSet[int]]:
    """
    Mine association rules using FP-Growth algorithm.

    Args:
        transactions: List of transactions.
        min_support: Minimum support count for frequent patterns.
        min_confidence: Minimum confidence for association rules.

    Returns:
        Dictionary mapping antecedent tuples to consequent sets.
    """
    print(f"Mining patterns with min_support={min_support}...")
    patterns = pyfpgrowth.find_frequent_patterns(transactions, min_support)
    print(f"Found {len(patterns)} frequent patterns")

    print(f"Generating rules with min_confidence={min_confidence}...")
    rules = pyfpgrowth.generate_association_rules(patterns, min_confidence)
    print(f"Generated {len(rules)} association rules")

    return rules


def save_rules(
    rules: Dict[Tuple[int, ...], FrozenSet[int]],
    output_path: str = "ruleBase.pkl",
) -> None:
    """
    Save association rules to a pickle file.

    Args:
        rules: Dictionary of association rules.
        output_path: Path to save the pickle file.
    """
    with open(output_path, "wb") as f:
        pickle.dump(rules, f, pickle.HIGHEST_PROTOCOL)
    print(f"Rules saved to {output_path}")


def run_fp_growth(
    rating_matrix_path: str = "../data/rating_matrix_reduce_anime30.npy",
    num_users: int = 100,
    min_rating: int = 8,
    min_support: int = 3,
    min_confidence: float = 0.85,
    output_path: str = "ruleBase.pkl",
) -> Dict[Tuple[int, ...], FrozenSet[int]]:
    """
    Run the complete FP-Growth pipeline.

    Args:
        rating_matrix_path: Path to the rating matrix.
        num_users: Number of users to process.
        min_rating: Minimum rating to consider as "liked".
        min_support: Minimum support for frequent patterns.
        min_confidence: Minimum confidence for rules.
        output_path: Path to save the rules.

    Returns:
        Dictionary of association rules.
    """
    print("Loading rating matrix...")
    rating_matrix = load_rating_matrix(rating_matrix_path, num_users)
    print(f"Matrix shape: {rating_matrix.shape}")

    print("\nConverting to transactions...")
    transactions = convert_to_transactions(rating_matrix, min_rating)
    print(f"Created {len(transactions)} transactions")

    print("\nMining association rules...")
    rules = mine_association_rules(transactions, min_support, min_confidence)

    save_rules(rules, output_path)

    return rules


if __name__ == "__main__":
    rules = run_fp_growth()
    print(f"\nSample rules: {list(rules.items())[:5]}")
