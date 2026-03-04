"""
ID Mapping Dictionary Generator.

This script creates mapping dictionaries between original IDs and
internal indices used in the rating matrix.

Output:
    - user_old_to_new.pkl: Dictionary mapping original user IDs to indices
    - anime_old_to_new.pkl: Dictionary mapping original anime IDs to indices
    - user_new_to_old.npy: Array mapping indices back to original user IDs
    - anime_new_to_old.npy: Array mapping indices back to original anime IDs
"""

import pickle
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def generate_id_mappings(
    rating_file_path: str = "rating.csv",
    sample_size: int = 1_000_000,
) -> Tuple[Dict[int, int], Dict[int, int], np.ndarray, np.ndarray]:
    """
    Generate ID mapping dictionaries and arrays.

    Args:
        rating_file_path: Path to the rating CSV file.
        sample_size: Number of rating records to process.

    Returns:
        A tuple containing:
        - user_old_to_new: Dict mapping original user IDs to indices
        - anime_old_to_new: Dict mapping original anime IDs to indices
        - user_new_to_old: Array mapping indices to original user IDs
        - anime_new_to_old: Array mapping indices to original anime IDs
    """
    # Load and filter data
    rating_df = pd.read_csv(rating_file_path)
    rating_df = rating_df[rating_df["rating"] != -1]
    rating_df = rating_df.head(sample_size)

    # Initialize mappings
    user_old_to_new: Dict[int, int] = {}
    user_new_to_old: List[int] = []
    anime_old_to_new: Dict[int, int] = {}
    anime_new_to_old: List[int] = []

    user_idx = 0
    anime_idx = 0

    # Build mappings
    for _, row in rating_df.iterrows():
        if row["user_id"] not in user_old_to_new:
            user_old_to_new[row["user_id"]] = user_idx
            user_idx += 1
            user_new_to_old.append(row["user_id"])

        if row["anime_id"] not in anime_old_to_new:
            anime_old_to_new[row["anime_id"]] = anime_idx
            anime_idx += 1
            anime_new_to_old.append(row["anime_id"])

    # Convert to numpy arrays
    user_new_to_old_arr = np.array(user_new_to_old)
    anime_new_to_old_arr = np.array(anime_new_to_old)

    return user_old_to_new, anime_old_to_new, user_new_to_old_arr, anime_new_to_old_arr


def save_mappings(
    user_old_to_new: Dict[int, int],
    anime_old_to_new: Dict[int, int],
    user_new_to_old: np.ndarray,
    anime_new_to_old: np.ndarray,
) -> None:
    """Save mapping dictionaries and arrays to files."""
    with open("user_old_to_new.pkl", "wb") as f:
        pickle.dump(user_old_to_new, f, pickle.HIGHEST_PROTOCOL)
    print("Saved: user_old_to_new.pkl (1/4)")

    with open("anime_old_to_new.pkl", "wb") as f:
        pickle.dump(anime_old_to_new, f, pickle.HIGHEST_PROTOCOL)
    print("Saved: anime_old_to_new.pkl (2/4)")

    np.save("user_new_to_old.npy", user_new_to_old)
    print("Saved: user_new_to_old.npy (3/4)")

    np.save("anime_new_to_old.npy", anime_new_to_old)
    print("Saved: anime_new_to_old.npy (4/4)")


if __name__ == "__main__":
    mappings = generate_id_mappings()
    save_mappings(*mappings)
    print("Done!")
