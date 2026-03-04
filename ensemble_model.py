"""
Ensemble Anime Recommendation System.

This module combines multiple recommendation strategies:
- Content-based filtering (cosine similarity on anime features)
- Collaborative filtering (matrix factorization predictions)
- Association rules (FP-Growth based recommendations)

The system can handle both existing users (with rating history) and
new users (cold start problem) by using different strategies.
"""

import pickle
from typing import List, Tuple, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from data import helper_func


class AnimeRecommender:
    """Ensemble anime recommendation system."""

    def __init__(
        self,
        mf_model_path: str = "BestMFModel.npy",
        anime_attributes_path: str = "anime_attribute.npy",
        rating_matrix_path: str = "rating_matrix1000000.npy",
        content_new_to_old_path: str = "anime_new_to_old_content.npy",
        content_old_to_new_path: str = "anime_old_to_new_content.pkl",
        mf_new_to_old_path: str = "data/anime_new_to_old.npy",
        fp_new_to_old_path: str = "data/anime_new_to_old_fp.npy",
        rule_base_path: str = "data/ruleBase.pkl",
    ):
        """
        Initialize the recommender system.

        Args:
            mf_model_path: Path to matrix factorization model predictions.
            anime_attributes_path: Path to anime feature matrix.
            rating_matrix_path: Path to user-item rating matrix.
            content_new_to_old_path: Path to content-based ID mapping.
            content_old_to_new_path: Path to content-based reverse mapping.
            mf_new_to_old_path: Path to MF model ID mapping.
            fp_new_to_old_path: Path to FP-Growth ID mapping.
            rule_base_path: Path to association rules.
        """
        print("Loading models and data...")

        # Load matrix factorization model
        self.mf_model = np.load(mf_model_path)

        # Load anime feature matrix for content-based filtering
        self.anime_attributes = np.load(anime_attributes_path)

        # Load rating matrix
        self.rating_matrix = list(np.load(rating_matrix_path))

        # Load ID mappings for content-based filtering
        self.content_new_to_old = np.load(content_new_to_old_path)
        with open(content_old_to_new_path, "rb") as f:
            self.content_old_to_new = pickle.load(f)

        # Load ID mappings for matrix factorization
        self.mf_new_to_old = np.load(mf_new_to_old_path)

        # Load ID mappings for FP-Growth
        self.fp_new_to_old = np.load(fp_new_to_old_path)

        # Load association rules
        with open(rule_base_path, "rb") as f:
            self.rule_base = pickle.load(f)

        print("Models loaded successfully!")

    def _get_content_based_recommendations(
        self,
        liked_anime_idx: int,
        liked_anime_names: List[str],
        top_k: int = 3,
    ) -> List[str]:
        """
        Get content-based recommendations using cosine similarity.

        Args:
            liked_anime_idx: Index of the user's favorite anime.
            liked_anime_names: Names of anime already liked by user.
            top_k: Number of recommendations to return.

        Returns:
            List of recommended anime names.
        """
        # Compute cosine similarity matrix
        similarity_matrix = cosine_similarity(self.anime_attributes)

        # Get similarities for the liked anime
        anime_similarities = list(enumerate(similarity_matrix[liked_anime_idx]))

        # Sort by similarity (descending)
        sorted_anime = sorted(anime_similarities, key=lambda x: x[1], reverse=True)

        # Get top-K recommendations, excluding already liked anime
        recommendations = []
        for anime_idx, _ in sorted_anime:
            anime_name = helper_func.get_anime_name(
                self.content_new_to_old[int(anime_idx)]
            )
            if anime_name not in liked_anime_names:
                recommendations.append(anime_name)
                if len(recommendations) >= top_k:
                    break

        return recommendations

    def _get_mf_recommendations(
        self,
        user_new_id: int,
        top_k: int = 3,
    ) -> List[Tuple[str, float]]:
        """
        Get collaborative filtering recommendations using MF predictions.

        Args:
            user_new_id: Internal user index.
            top_k: Number of recommendations to return.

        Returns:
            List of (anime_name, predicted_rating) tuples.
        """
        # Get predicted ratings for this user
        predicted_ratings = self.mf_model[int(user_new_id)]
        actual_ratings = self.rating_matrix[int(user_new_id)]

        # Find unrated items with high predicted ratings
        candidates = []
        for item_idx in range(len(actual_ratings)):
            if actual_ratings[item_idx] == 0:  # Not yet rated
                candidates.append([predicted_ratings[item_idx], item_idx])

        # Sort by predicted rating (descending)
        candidates.sort(key=lambda x: x[0], reverse=True)

        # Get top-K recommendations
        recommendations = []
        for i in range(min(top_k, len(candidates))):
            anime_name = helper_func.get_anime_name(
                self.mf_new_to_old[candidates[i][1]]
            )
            predicted_rating = candidates[i][0]
            recommendations.append((anime_name, predicted_rating))

        return recommendations

    def _get_rule_based_recommendations(
        self,
        liked_anime_indices: List[int],
    ) -> List[str]:
        """
        Get recommendations using association rules.

        Args:
            liked_anime_indices: List of anime indices the user likes.

        Returns:
            List of recommended anime names.
        """
        key = tuple(liked_anime_indices)

        if key not in self.rule_base:
            return []

        # Get consequent from rules
        consequent = self.rule_base[key]
        consequent_list = list(list(consequent)[0])

        # Convert indices to anime names
        recommendations = [
            helper_func.get_anime_name(self.fp_new_to_old[idx])
            for idx in consequent_list
        ]

        return recommendations

    def recommend_for_existing_user(self, user_id: int) -> List:
        """
        Generate recommendations for an existing user.

        Combines content-based and collaborative filtering approaches.

        Args:
            user_id: Original user ID.

        Returns:
            List of recommended anime (mix of names and (name, score) tuples).
        """
        print("-" * 60)
        print("Welcome back!")
        print("-" * 60)

        # Get user's internal ID
        user_new_id = helper_func.get_user_new_id(user_id)

        # Get user's liked anime
        liked_anime, liked_anime_names = helper_func.get_user_like(user_id)

        # Get content-based recommendations
        best_anime_old_id = liked_anime[0][0]
        best_anime_new_id = self.content_old_to_new[best_anime_old_id]
        content_recommendations = self._get_content_based_recommendations(
            best_anime_new_id, liked_anime_names, top_k=3
        )

        # Get MF recommendations
        mf_recommendations = self._get_mf_recommendations(user_new_id, top_k=3)

        # Combine recommendations
        combined = content_recommendations + mf_recommendations

        return combined

    def recommend_for_new_user(self) -> List[str]:
        """
        Generate recommendations for a new user (cold start).

        Uses association rules and content-based filtering based on
        user's initial anime selections.

        Returns:
            List of recommended anime names.
        """
        print("-" * 60)
        print("Welcome, new user!")
        print("Please select some anime you like to get personalized recommendations.")
        print("-" * 60)

        # Display available anime options (top 30 from FP-Growth)
        liked_indices = []
        while True:
            print("\nAvailable anime:")
            for i in range(30):
                anime_name = helper_func.get_anime_name(self.fp_new_to_old[i])
                print(f"  {i}: {anime_name}")

            print("\nEnter anime number (or any non-number to finish):")
            user_input = input()

            if user_input.isdigit() and 0 <= int(user_input) < 30:
                liked_indices.append(int(user_input))
                print(f"Added! Current selections: {liked_indices}")
            else:
                break

        if not liked_indices:
            print("No selections made.")
            return []

        # Get rule-based recommendations
        rule_recommendations = self._get_rule_based_recommendations(liked_indices)

        # Get content-based recommendations using first liked anime
        first_liked_old_id = self.fp_new_to_old[liked_indices[0]]
        liked_anime_names = [
            helper_func.get_anime_name(self.fp_new_to_old[idx])
            for idx in liked_indices
        ]

        # Compute content-based recommendations
        similarity_matrix = cosine_similarity(self.anime_attributes)
        anime_similarities = list(enumerate(similarity_matrix[first_liked_old_id]))
        sorted_anime = sorted(anime_similarities, key=lambda x: x[1], reverse=True)

        content_recommendations = []
        for anime_idx, _ in sorted_anime:
            anime_name = helper_func.get_anime_name(
                self.content_new_to_old[int(anime_idx)]
            )
            if anime_name not in liked_anime_names:
                content_recommendations.append(anime_name)
                if len(content_recommendations) >= 5:
                    break

        # Combine recommendations
        combined = rule_recommendations + content_recommendations

        return combined

    def recommend(self, user_id: int) -> List:
        """
        Main recommendation entry point.

        Automatically selects the appropriate strategy based on whether
        the user exists in the database.

        Args:
            user_id: Original user ID.

        Returns:
            List of recommendations.
        """
        if helper_func.is_user_in_database(user_id):
            return self.recommend_for_existing_user(user_id)
        else:
            return self.recommend_for_new_user()


def main():
    """Main entry point for the recommendation system."""
    print("=" * 60)
    print("Welcome to Anime Recommender System")
    print("=" * 60)

    # Initialize recommender
    recommender = AnimeRecommender()

    print("\nPlease enter your user ID:")
    user_id = int(input())

    # Get recommendations
    recommendations = recommender.recommend(user_id)

    # Display results
    print("\n" + "=" * 60)
    print("We recommend these anime for you:")
    print("=" * 60)
    for rec in recommendations:
        if isinstance(rec, tuple):
            print(f"  - {rec[0]} (predicted rating: {rec[1]:.2f})")
        else:
            print(f"  - {rec}")


if __name__ == "__main__":
    main()
