"""
Rating Matrix Generator.

This script generates a rating matrix from the raw rating data.
It maps original user and anime IDs to internal indices for efficient
matrix operations.

Output:
    - rating_matrix1000000.npy: The generated rating matrix
"""

import numpy as np
import pandas as pd


def generate_rating_matrix(
    rating_file_path: str = "data/rating.csv",
    output_path: str = "rating_matrix1000000.npy",
    sample_size: int = 1_000_000,
) -> np.ndarray:
    """
    Generate a rating matrix from the rating CSV file.

    Args:
        rating_file_path: Path to the rating CSV file.
        output_path: Path to save the output numpy array.
        sample_size: Number of rating records to process.

    Returns:
        The generated rating matrix as a numpy array.
    """
    # Load and filter data
    rating_df = pd.read_csv(rating_file_path)
    rating_df = rating_df[rating_df["rating"] != -1]
    rating_df = rating_df.head(sample_size)

    # Create ID mappings
    user_mapping = {}
    anime_mapping = {}
    user_count = 0
    anime_count = 0

    for _, row in rating_df.iterrows():
        if row["user_id"] not in user_mapping:
            user_mapping[row["user_id"]] = user_count
            user_count += 1
        if row["anime_id"] not in anime_mapping:
            anime_mapping[row["anime_id"]] = anime_count
            anime_count += 1

    # Initialize rating matrix
    num_users, num_anime = user_count, anime_count
    rating_matrix = np.zeros((num_users, num_anime), dtype=np.float32)

    # Fill the rating matrix
    for _, row in rating_df.iterrows():
        user_idx = user_mapping[row["user_id"]]
        anime_idx = anime_mapping[row["anime_id"]]
        rating_matrix[user_idx][anime_idx] = row["rating"]

    print(f"Rating matrix shape: {rating_matrix.shape}")
    np.save(output_path, rating_matrix)

    return rating_matrix


if __name__ == "__main__":
    generate_rating_matrix()
