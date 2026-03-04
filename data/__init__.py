"""
Data processing module for the anime recommendation system.

This module provides utilities for:
- Loading and preprocessing anime/rating data
- ID mapping between original and internal indices
- Helper functions for data retrieval
"""

from .helper_func import (
    get_anime_name,
    get_user_like,
    get_anime_old_id,
    get_user_old_id,
    is_user_in_database,
    get_user_new_id,
    get_anime_new_id,
)

__all__ = [
    "get_anime_name",
    "get_user_like",
    "get_anime_old_id",
    "get_user_old_id",
    "is_user_in_database",
    "get_user_new_id",
    "get_anime_new_id",
]
