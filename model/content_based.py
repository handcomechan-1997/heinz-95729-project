"""
Content-Based Feature Extraction.

This module vectorizes anime based on their type and genre attributes,
creating feature vectors for content-based filtering.

Output:
    - anime_attribute.npy: Anime feature matrix
    - anime_new_to_old_content.npy: Index to original ID mapping
    - anime_old_to_new_content.pkl: Original ID to index mapping
"""

import pickle
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def extract_genre_and_type_features(
    anime_file_path: str = "data/anime.csv",
) -> Tuple[Dict[str, int], Dict[str, int], int, int]:
    """
    Extract unique genres and types from the anime dataset.

    Args:
        anime_file_path: Path to the anime CSV file.

    Returns:
        A tuple containing:
        - genre_mapping: Dict mapping genre names to indices
        - type_mapping: Dict mapping type names to indices
        - num_genres: Total number of unique genres
        - num_types: Total number of unique types
    """
    anime_df = pd.read_csv(anime_file_path)

    genre_mapping: Dict[str, int] = {}
    type_mapping: Dict[str, int] = {}
    genre_count = 0
    type_count = 0

    for _, row in anime_df.iterrows():
        # Skip rows without genre information
        if not isinstance(row["genre"], str):
            continue

        # Process genres
        genres = [g.strip() for g in row["genre"].split(",")]
        for genre in genres:
            if genre not in genre_mapping:
                genre_mapping[genre] = genre_count
                genre_count += 1

        # Process type
        anime_type = row["type"]
        if anime_type not in type_mapping:
            type_mapping[anime_type] = type_count
            type_count += 1

    print(f"Found {genre_count} genres and {type_count} types")
    return genre_mapping, type_mapping, genre_count, type_count


def build_anime_feature_matrix(
    anime_file_path: str = "data/anime.csv",
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """
    Build feature matrix for all anime.

    Each anime is represented as a binary vector where:
    - First N elements represent genre presence
    - Last M elements represent type presence

    Args:
        anime_file_path: Path to the anime CSV file.

    Returns:
        A tuple containing:
        - feature_matrix: Numpy array of shape (num_anime, num_features)
        - new_to_old_mapping: Array mapping indices to original anime IDs
        - old_to_new_mapping: Dict mapping original IDs to indices
    """
    anime_df = pd.read_csv(anime_file_path)

    # First pass: extract features
    genre_mapping, type_mapping, num_genres, num_types = extract_genre_and_type_features(
        anime_file_path
    )
    num_features = num_genres + num_types

    # Second pass: build feature matrix
    feature_vectors: List[List[int]] = []
    new_to_old: List[int] = []
    old_to_new: Dict[int, int] = {}
    current_idx = 0

    for _, row in anime_df.iterrows():
        if not isinstance(row["genre"], str):
            continue

        # Initialize feature vector
        feature_vector = [0] * num_features

        # Set genre features
        genres = [g.strip() for g in row["genre"].split(",")]
        for genre in genres:
            feature_vector[genre_mapping[genre]] = 1

        # Set type feature
        type_idx = num_genres + type_mapping[row["type"]]
        feature_vector[type_idx] = 1

        # Update mappings
        feature_vectors.append(feature_vector)
        old_to_new[row["anime_id"]] = current_idx
        new_to_old.append(row["anime_id"])
        current_idx += 1

    print(f"Processed {current_idx} anime")
    feature_matrix = np.array(feature_vectors)
    new_to_old_array = np.array(new_to_old)

    return feature_matrix, new_to_old_array, old_to_new


def save_feature_data(
    feature_matrix: np.ndarray,
    new_to_old: np.ndarray,
    old_to_new: Dict[int, int],
) -> None:
    """Save feature matrix and mappings to files."""
    np.save("anime_attribute.npy", feature_matrix)
    np.save("anime_new_to_old_content.npy", new_to_old)

    with open("anime_old_to_new_content.pkl", "wb") as f:
        pickle.dump(old_to_new, f, pickle.HIGHEST_PROTOCOL)

    print("Feature data saved successfully")


if __name__ == "__main__":
    feature_matrix, new_to_old, old_to_new = build_anime_feature_matrix()
    save_feature_data(feature_matrix, new_to_old, old_to_new)
