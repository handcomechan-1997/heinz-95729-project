"""
Helper functions for anime recommendation system.

This module provides utility functions for:
- Mapping between original IDs and internal indices
- Retrieving anime information
- Getting user preferences
"""

from typing import List, Tuple, Optional
import pickle

import numpy as np
import pandas as pd


# Constants for file paths
DATA_DIR = "data"
ANIME_CSV = f"{DATA_DIR}/anime.csv"
RATING_CSV = f"{DATA_DIR}/rating.csv"
USER_OLD_TO_NEW_PKL = f"{DATA_DIR}/user_old_to_new.pkl"
ANIME_OLD_TO_NEW_PKL = "anime_old_to_new.pkl"
USER_NEW_TO_OLD_NPY = f"{DATA_DIR}/user_new_to_old.npy"
ANIME_NEW_TO_OLD_NPY = f"{DATA_DIR}/anime_new_to_old.npy"


def get_anime_name(anime_id: int) -> Optional[str]:
    """
    Get the name of an anime by its original ID.

    Args:
        anime_id: The original anime ID from the dataset.

    Returns:
        The name of the anime, or None if not found.
    """
    anime_df = pd.read_csv(ANIME_CSV)
    anime_row = anime_df[anime_df["anime_id"] == anime_id]
    
    for _, row in anime_row.iterrows():
        return row["name"]
    
    return None


def get_user_like(user_id: int) -> Tuple[List[List[int]], List[str]]:
    """
    Get the list of anime that a user likes, sorted by rating.

    Args:
        user_id: The original user ID.

    Returns:
        A tuple containing:
        - List of [anime_id, rating] pairs sorted by rating (descending)
        - List of anime names
    """
    rating_df = pd.read_csv(RATING_CSV)
    user_ratings = rating_df[rating_df["user_id"] == user_id]
    user_ratings = user_ratings[user_ratings["rating"] != -1]

    liked_anime = []
    for _, row in user_ratings.iterrows():
        liked_anime.append([row["anime_id"], row["rating"]])

    # Sort by rating in descending order
    liked_anime = sorted(liked_anime, key=lambda x: x[1], reverse=True)
    liked_anime_names = [get_anime_name(anime[0]) for anime in liked_anime]

    print(f"We found that you like: {liked_anime_names}")
    return liked_anime, liked_anime_names


def get_anime_old_id(new_id: int) -> int:
    """
    Convert internal anime index to original anime ID.

    Args:
        new_id: The internal index used in the rating matrix.

    Returns:
        The original anime ID.
    """
    mapping = np.load(ANIME_NEW_TO_OLD_NPY)
    return int(mapping[new_id])


def get_user_old_id(new_id: int) -> int:
    """
    Convert internal user index to original user ID.

    Args:
        new_id: The internal index used in the rating matrix.

    Returns:
        The original user ID.
    """
    mapping = np.load(USER_NEW_TO_OLD_NPY)
    return int(mapping[new_id])


def is_user_in_database(user_id: int) -> bool:
    """
    Check if a user exists in the database.

    Args:
        user_id: The original user ID to check.

    Returns:
        True if the user exists, False otherwise.
    """
    with open(USER_OLD_TO_NEW_PKL, "rb") as f:
        user_mapping = pickle.load(f)
        return user_id in user_mapping


# Alias for backward compatibility
isIn = is_user_in_database


def get_user_new_id(user_id: int) -> int:
    """
    Convert original user ID to internal index.

    Args:
        user_id: The original user ID.

    Returns:
        The internal index used in the rating matrix.
    """
    with open(USER_OLD_TO_NEW_PKL, "rb") as f:
        user_mapping = pickle.load(f)
        return user_mapping[user_id]


def get_anime_new_id(anime_id: int) -> int:
    """
    Convert original anime ID to internal index.

    Args:
        anime_id: The original anime ID.

    Returns:
        The internal index used in the rating matrix.
    """
    with open(ANIME_OLD_TO_NEW_PKL, "rb") as f:
        anime_mapping = pickle.load(f)
        return anime_mapping[anime_id]
