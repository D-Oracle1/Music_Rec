"""
Content-Based Filtering Service.

Algorithm
---------
1. Encode every song in the catalog into a numeric feature vector
   (genre OHE + mood OHE + scaled audio features).
2. Build a "user profile" by averaging the feature vectors of all songs
   the user has liked, weighted by their ratings.
3. Compute cosine similarity between the user profile and every song
   not yet liked by the user.
4. Return the top-N candidates with their normalised scores.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from app.models import Song, UserSongLike
from app.utils.encoders import songs_to_matrix, song_to_vector
from app.utils.similarity import cosine_similarity_vector, min_max_normalise

logger = logging.getLogger(__name__)


@dataclass
class ContentScore:
    song_id: int
    score: float          # normalised [0, 1]


@dataclass
class ContentBasedRecommender:
    """Stateless content-based recommender; instantiate per request or reuse."""

    # All songs in the catalog (fetched from DB before calling recommend)
    all_songs: Sequence[Song] = field(default_factory=list)

    def _build_user_profile(
        self,
        liked_songs: Sequence[Song],
        ratings: Sequence[float],
    ) -> np.ndarray | None:
        """
        Weighted average of feature vectors for the songs a user liked.

        Returns None if there are no liked songs.
        """
        if not liked_songs:
            return None

        weights = np.asarray(ratings, dtype=np.float64)
        # Normalise weights so they sum to 1
        total = weights.sum()
        if total == 0:
            weights = np.ones(len(liked_songs)) / len(liked_songs)
        else:
            weights /= total

        matrix = songs_to_matrix(liked_songs)  # (n, d)
        profile = (matrix.T @ weights)          # (d,)
        return profile

    def recommend(
        self,
        liked_songs: Sequence[Song],
        ratings: Sequence[float],
        top_n: int = 10,
        exclude_ids: set[int] | None = None,
    ) -> list[ContentScore]:
        """
        Compute content-based scores for all non-excluded songs.

        Parameters
        ----------
        liked_songs  : Songs the user has interacted with.
        ratings      : Corresponding ratings (same order as liked_songs).
        top_n        : How many results to return.
        exclude_ids  : Song IDs to exclude (e.g. already liked).

        Returns
        -------
        List of ContentScore sorted descending by score.
        """
        if not self.all_songs:
            logger.warning("ContentBasedRecommender called with empty catalog.")
            return []

        exclude = (exclude_ids or set())
        candidates = [s for s in self.all_songs if s.id not in exclude]

        if not candidates:
            return []

        user_profile = self._build_user_profile(liked_songs, ratings)

        if user_profile is None:
            # No profile – fall through to caller for popularity fallback
            logger.debug("No liked songs to build user profile from.")
            return []

        candidate_matrix = songs_to_matrix(candidates)  # (m, d)
        raw_scores = cosine_similarity_vector(user_profile, candidate_matrix)
        norm_scores = min_max_normalise(raw_scores)

        scored = sorted(
            zip(candidates, norm_scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [ContentScore(song_id=s.id, score=float(sc)) for s, sc in scored[:top_n]]

    # ------------------------------------------------------------------
    # Convenience: score for a *specific* set of song IDs (used by hybrid)
    # ------------------------------------------------------------------
    def score_songs(
        self,
        liked_songs: Sequence[Song],
        ratings: Sequence[float],
        candidate_songs: Sequence[Song],
    ) -> dict[int, float]:
        """
        Return a mapping {song_id: normalised_content_score} for exactly
        the given candidate_songs.  Used by the hybrid layer to align scores.
        """
        if not candidate_songs or not liked_songs:
            return {s.id: 0.0 for s in candidate_songs}

        user_profile = self._build_user_profile(liked_songs, ratings)
        if user_profile is None:
            return {s.id: 0.0 for s in candidate_songs}

        matrix = songs_to_matrix(candidate_songs)
        raw_scores = cosine_similarity_vector(user_profile, matrix)
        norm_scores = min_max_normalise(raw_scores)
        return {s.id: float(sc) for s, sc in zip(candidate_songs, norm_scores)}
