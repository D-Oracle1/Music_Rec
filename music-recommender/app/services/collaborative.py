"""
Collaborative Filtering Service.

Implements both:
  A) Item-based CF  (REQUIRED)
  B) User-based CF  (OPTIONAL, toggled by use_user_based flag)

Both use cosine similarity.  No external CF library required.

Item-based Algorithm
---------------------
1. Build a user-item rating matrix  R  (shape: users × songs).
2. Compute item-item cosine similarity matrix  S  (songs × songs).
3. For target user u:
   a. Get the set I_u of items the user has interacted with and their ratings r.
   b. For each candidate item j (not in I_u):
        score(j) = Σ_{i ∈ I_u} S[i,j] × r[i]  /  Σ_{i ∈ I_u} |S[i,j]|
      (weighted average of similarities to liked items, normalised by sum of weights)
4. Normalise scores to [0, 1] and return top-N.

User-based Algorithm
--------------------
1. Build user-item rating matrix R.
2. Compute user-user cosine similarity.
3. For target user u find top-K similar users.
4. For each candidate item j not liked by u:
        score(j) = Σ_{v ∈ KNN(u)} sim(u,v) × R[v,j]  /  Σ |sim(u,v)|
5. Normalise and return top-N.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from app.models import UserSongLike
from app.utils.similarity import cosine_similarity_matrix, min_max_normalise

logger = logging.getLogger(__name__)

# Minimum number of users / items required before CF is attempted
MIN_USERS: int = 2
MIN_ITEMS: int = 2
# K nearest neighbours for user-based CF
K_NEIGHBOURS: int = 10


@dataclass
class CollabScore:
    song_id: int
    score: float  # normalised [0, 1]


@dataclass
class CollaborativeRecommender:
    """
    Builds in-memory data structures from interaction records.
    Should be instantiated fresh or cached per request window.
    """
    interactions: Sequence[UserSongLike] = field(default_factory=list)

    # Internal state (populated by _build_matrix)
    _user_ids: list[int] = field(default_factory=list, init=False, repr=False)
    _song_ids: list[int] = field(default_factory=list, init=False, repr=False)
    _matrix: np.ndarray = field(default_factory=lambda: np.empty((0, 0)), init=False, repr=False)
    _built: bool = field(default=False, init=False, repr=False)

    # ------------------------------------------------------------------
    # Matrix construction
    # ------------------------------------------------------------------

    def _build_matrix(self) -> bool:
        """
        Construct the user-item rating matrix from interactions.

        Returns True if the matrix is usable, False otherwise.
        """
        if self._built:
            return bool(self._matrix.size)

        self._built = True
        if not self.interactions:
            return False

        self._user_ids = sorted({i.user_id for i in self.interactions})
        self._song_ids = sorted({i.song_id for i in self.interactions})

        if len(self._user_ids) < MIN_USERS or len(self._song_ids) < MIN_ITEMS:
            logger.debug(
                "Too few users (%d) or items (%d) for CF.",
                len(self._user_ids),
                len(self._song_ids),
            )
            return False

        u_idx = {u: i for i, u in enumerate(self._user_ids)}
        s_idx = {s: i for i, s in enumerate(self._song_ids)}

        R = np.zeros((len(self._user_ids), len(self._song_ids)), dtype=np.float64)
        for like in self.interactions:
            R[u_idx[like.user_id], s_idx[like.song_id]] = like.rating

        self._matrix = R
        return True

    # ------------------------------------------------------------------
    # Item-based CF
    # ------------------------------------------------------------------

    def recommend_item_based(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_ids: set[int] | None = None,
    ) -> list[CollabScore]:
        """Return item-based CF recommendations for user_id."""
        if not self._build_matrix():
            return []

        if user_id not in self._user_ids:
            logger.debug("user_id=%d not in interaction matrix (item-based CF).", user_id)
            return []

        exclude = exclude_ids or set()
        u_idx = {u: i for i, u in enumerate(self._user_ids)}
        s_idx = {s: i for i, s in enumerate(self._song_ids)}

        user_row = self._matrix[u_idx[user_id]]  # (n_songs,)
        liked_mask = user_row > 0                 # boolean mask of rated items

        if liked_mask.sum() == 0:
            return []

        # Compute item-item cosine similarity  (n_songs × n_songs)
        item_sim = cosine_similarity_matrix(self._matrix.T)  # T → items as rows

        # Candidate songs: in matrix AND not excluded
        candidate_indices = [
            i for i, sid in enumerate(self._song_ids)
            if sid not in exclude and not liked_mask[i]
        ]

        if not candidate_indices:
            return []

        scores: list[CollabScore] = []
        liked_indices = np.where(liked_mask)[0]
        liked_ratings = user_row[liked_indices]

        for ci in candidate_indices:
            sim_vec = item_sim[ci, liked_indices]          # similarity to each liked item
            weight_sum = np.abs(sim_vec).sum()
            if weight_sum < 1e-9:
                score = 0.0
            else:
                score = float((sim_vec * liked_ratings).sum() / weight_sum)
            scores.append(CollabScore(song_id=self._song_ids[ci], score=score))

        # Normalise
        raw = np.array([s.score for s in scores], dtype=np.float64)
        norm = min_max_normalise(raw)
        for s, n in zip(scores, norm):
            s.score = float(n)

        return sorted(scores, key=lambda x: x.score, reverse=True)[:top_n]

    # ------------------------------------------------------------------
    # User-based CF (bonus)
    # ------------------------------------------------------------------

    def recommend_user_based(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_ids: set[int] | None = None,
        k_neighbours: int = K_NEIGHBOURS,
    ) -> list[CollabScore]:
        """Return user-based CF recommendations for user_id."""
        if not self._build_matrix():
            return []

        if user_id not in self._user_ids:
            logger.debug("user_id=%d not in interaction matrix (user-based CF).", user_id)
            return []

        exclude = exclude_ids or set()
        u_idx = {u: i for i, u in enumerate(self._user_ids)}

        user_sim = cosine_similarity_matrix(self._matrix)  # users × users
        target_idx = u_idx[user_id]
        sim_row = user_sim[target_idx].copy()
        sim_row[target_idx] = 0.0  # exclude self

        k = min(k_neighbours, len(self._user_ids) - 1)
        if k == 0:
            return []

        neighbour_indices = np.argsort(sim_row)[-k:][::-1]
        neighbour_sims = sim_row[neighbour_indices]

        if neighbour_sims.sum() < 1e-9:
            return []

        # Aggregate neighbour ratings for each candidate song
        user_row = self._matrix[target_idx]
        liked_mask = user_row > 0

        candidate_indices = [
            i for i, sid in enumerate(self._song_ids)
            if sid not in exclude and not liked_mask[i]
        ]

        if not candidate_indices:
            return []

        scores: list[CollabScore] = []
        for ci in candidate_indices:
            neighbour_ratings = self._matrix[neighbour_indices, ci]
            weight_sum = np.abs(neighbour_sims[neighbour_ratings > 0]).sum()
            if weight_sum < 1e-9:
                score = 0.0
            else:
                score = float(
                    (neighbour_sims * neighbour_ratings).sum() / weight_sum
                )
            scores.append(CollabScore(song_id=self._song_ids[ci], score=score))

        raw = np.array([s.score for s in scores], dtype=np.float64)
        norm = min_max_normalise(raw)
        for s, n in zip(scores, norm):
            s.score = float(n)

        return sorted(scores, key=lambda x: x.score, reverse=True)[:top_n]

    # ------------------------------------------------------------------
    # Score a specific set of candidates (used by hybrid layer)
    # ------------------------------------------------------------------

    def score_songs(
        self,
        user_id: int,
        candidate_song_ids: Sequence[int],
        use_user_based: bool = False,
    ) -> dict[int, float]:
        """
        Return a mapping {song_id: normalised_collab_score} for exactly
        the given candidate_song_ids.
        """
        if not candidate_song_ids:
            return {}

        exclude = set()  # no exclusions – we score all candidates explicitly
        if use_user_based:
            results = self.recommend_user_based(
                user_id=user_id, top_n=len(candidate_song_ids) + 1, exclude_ids=exclude
            )
        else:
            results = self.recommend_item_based(
                user_id=user_id, top_n=len(candidate_song_ids) + 1, exclude_ids=exclude
            )

        score_map = {r.song_id: r.score for r in results}
        # Songs not present in CF results get score 0
        return {sid: score_map.get(sid, 0.0) for sid in candidate_song_ids}
