"""
Content-Based Recommendation.

This module provides content-based anime recommendations using
cosine similarity between anime feature vectors.
"""

from typing import List, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from data import helper_func


def get_similar_anime(
    liked_anime_idx: int,
    anime_attributes: np.ndarray,
    anime_new_to_old: np.ndarray,
    excluded_names: List[str],
    top_k: int = 5,
) -> List[str]:
    """
    Get top-K similar anime based on content features.

    Args:
        liked_anime_idx: Index of the liked anime in the feature matrix.
        anime_attributes: Feature matrix for all anime.
        anime_new_to_old: Mapping from indices to original anime IDs.
        excluded_names: List of anime names to exclude from recommendations.
        top_k: Number of recommendations to return.

    Returns:
        List of recommended anime names.
    """
    # Compute cosine similarity
    similarity_matrix = cosine_similarity(anime_attributes)
    anime_similarities = list(enumerate(similarity_matrix[liked_anime_idx]))

    # Sort by similarity (descending)
    sorted_anime = sorted(anime_similarities, key=lambda x: x[1], reverse=True)

    # Get top-K recommendations, excluding already liked anime
    recommendations = []
    for anime_idx, _ in sorted_anime:
        anime_name = helper_func.get_anime_name(anime_new_to_old[int(anime_idx)])

        if anime_name not in excluded_names:
            recommendations.append(anime_name)
            if len(recommendations) >= top_k:
                break

    return recommendations


def recommend_for_user(user_id: int, top_k: int = 5) -> List[str]:
    """
    Generate content-based recommendations for a user.

    Args:
        user_id: The original user ID.
        top_k: Number of recommendations to return.

    Returns:
        List of recommended anime names.
    """
    import pickle

    # Load feature data
    anime_attributes = np.load("anime_attribute.npy")
    anime_new_to_old = np.load("anime_new_to_old_content.npy")

    with open("anime_old_to_new_content.pkl", "rb") as f:
        anime_old_to_new = pickle.load(f)

    # Get user's liked anime
    liked_anime, liked_anime_names = helper_func.get_user_like(user_id)

    if not liked_anime:
        return []

    # Use the highest-rated anime as the reference
    best_anime_id = liked_anime[0][0]
    best_anime_idx = anime_old_to_new.get(best_anime_id)

    if best_anime_idx is None:
        return []

    # Get similar anime
    recommendations = get_similar_anime(
        best_anime_idx,
        anime_attributes,
        anime_new_to_old,
        liked_anime_names,
        top_k,
    )

    return recommendations


if __name__ == "__main__":
    print("Enter user ID:")
    user_id = int(input())
    recommendations = recommend_for_user(user_id)
    print(f"Recommended anime: {recommendations}")
