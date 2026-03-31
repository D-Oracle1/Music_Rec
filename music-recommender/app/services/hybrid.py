"""
Hybrid Recommender Service.

Combines Content-Based and Collaborative Filtering:

    final_score = alpha * content_score + (1 - alpha) * collaborative_score

Strategy selection
------------------
cold_start  – user has fewer than MIN_INTERACTIONS_FOR_CF likes
              → content_only using catalog-wide popularity seed, or pure
                content similarity if catalog is already seeded.
active      – user has enough interactions → hybrid

Popularity fallback
-------------------
If neither method yields results (e.g. empty catalog), fall back to the
globally most-liked songs as a deterministic popularity ranking.

Caching
-------
Recommendations are memoised in a module-level dict keyed by
(user_id, top_n, alpha) with a configurable TTL (seconds).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import NamedTuple

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Song, User, UserSongLike
from app.schemas import RecommendationResponse, RecommendedSong, SongResponse
from app.services.content_based import ContentBasedRecommender
from app.services.collaborative import CollaborativeRecommender

logger = logging.getLogger(__name__)
settings = get_settings()


# ---------------------------------------------------------------------------
# Simple TTL cache
# ---------------------------------------------------------------------------

class _CacheEntry(NamedTuple):
    result: RecommendationResponse
    expires_at: float


_cache: dict[tuple, _CacheEntry] = {}


def _cache_get(key: tuple) -> RecommendationResponse | None:
    entry = _cache.get(key)
    if entry and time.monotonic() < entry.expires_at:
        return entry.result
    if entry:
        del _cache[key]
    return None


def _cache_set(key: tuple, result: RecommendationResponse) -> None:
    _cache[key] = _CacheEntry(result=result, expires_at=time.monotonic() + settings.CACHE_TTL_SECONDS)


def invalidate_cache(user_id: int | None = None) -> None:
    """Invalidate recommendation cache.  Pass user_id to clear only that user's entries."""
    global _cache
    if user_id is None:
        _cache.clear()
    else:
        _cache = {k: v for k, v in _cache.items() if k[0] != user_id}


# ---------------------------------------------------------------------------
# Hybrid Recommender
# ---------------------------------------------------------------------------

@dataclass
class HybridRecommender:
    db: Session

    def recommend(
        self,
        user_id: int,
        top_n: int | None = None,
        alpha: float | None = None,
    ) -> RecommendationResponse:
        _top_n = top_n if top_n is not None else settings.TOP_N_RECOMMENDATIONS
        _alpha = alpha if alpha is not None else settings.HYBRID_ALPHA

        cache_key = (user_id, _top_n, round(_alpha, 4))
        cached = _cache_get(cache_key)
        if cached is not None:
            logger.debug("Cache hit for user_id=%d", user_id)
            return cached

        result = self._compute(user_id, _top_n, _alpha)
        _cache_set(cache_key, result)
        return result

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def _compute(self, user_id: int, top_n: int, alpha: float) -> RecommendationResponse:
        # --- Load user's liked songs ---
        likes: list[UserSongLike] = (
            self.db.query(UserSongLike)
            .filter(UserSongLike.user_id == user_id)
            .all()
        )
        liked_song_ids: set[int] = {like.song_id for like in likes}

        # --- Load full catalog ---
        all_songs: list[Song] = self.db.query(Song).all()
        if not all_songs:
            logger.warning("Empty song catalog – cannot generate recommendations.")
            return RecommendationResponse(
                user_id=user_id,
                strategy="popularity",
                recommendations=[],
                total=0,
                alpha=alpha,
            )

        liked_songs: list[Song] = [s for s in all_songs if s.id in liked_song_ids]
        liked_ratings: list[float] = []
        song_rating_map: dict[int, float] = {like.song_id: like.rating for like in likes}
        for s in liked_songs:
            liked_ratings.append(song_rating_map[s.id])

        n_interactions = len(likes)
        is_cold_start = n_interactions < settings.MIN_INTERACTIONS_FOR_CF

        # --- Choose strategy ---
        if is_cold_start:
            strategy = "content_only"
            recs = self._cold_start_recommendations(
                all_songs=all_songs,
                liked_songs=liked_songs,
                liked_ratings=liked_ratings,
                liked_song_ids=liked_song_ids,
                top_n=top_n,
            )
        else:
            strategy = "hybrid"
            recs = self._hybrid_recommendations(
                all_songs=all_songs,
                liked_songs=liked_songs,
                liked_ratings=liked_ratings,
                liked_song_ids=liked_song_ids,
                all_likes=self.db.query(UserSongLike).all(),
                user_id=user_id,
                top_n=top_n,
                alpha=alpha,
            )

        # --- Popularity fallback if still empty ---
        if not recs:
            strategy = "popularity"
            recs = self._popularity_recommendations(
                all_songs=all_songs,
                liked_song_ids=liked_song_ids,
                top_n=top_n,
            )

        return RecommendationResponse(
            user_id=user_id,
            strategy=strategy,
            recommendations=recs,
            total=len(recs),
            alpha=alpha,
        )

    # ------------------------------------------------------------------
    # Cold-start: content-based only (or popularity if no likes at all)
    # ------------------------------------------------------------------

    def _cold_start_recommendations(
        self,
        all_songs: list[Song],
        liked_songs: list[Song],
        liked_ratings: list[float],
        liked_song_ids: set[int],
        top_n: int,
    ) -> list[RecommendedSong]:
        if not liked_songs:
            return []

        cb = ContentBasedRecommender(all_songs=all_songs)
        cb_scores = cb.recommend(
            liked_songs=liked_songs,
            ratings=liked_ratings,
            top_n=top_n,
            exclude_ids=liked_song_ids,
        )

        song_map = {s.id: s for s in all_songs}
        return [
            RecommendedSong(
                song=SongResponse.model_validate(song_map[cs.song_id]),
                score=cs.score,
                content_score=cs.score,
                collaborative_score=None,
            )
            for cs in cb_scores
            if cs.song_id in song_map
        ]

    # ------------------------------------------------------------------
    # Hybrid: blend content + collaborative
    # ------------------------------------------------------------------

    def _hybrid_recommendations(
        self,
        all_songs: list[Song],
        liked_songs: list[Song],
        liked_ratings: list[float],
        liked_song_ids: set[int],
        all_likes: list[UserSongLike],
        user_id: int,
        top_n: int,
        alpha: float,
    ) -> list[RecommendedSong]:
        candidate_songs = [s for s in all_songs if s.id not in liked_song_ids]
        if not candidate_songs:
            return []

        # -- Content scores --
        cb = ContentBasedRecommender(all_songs=all_songs)
        content_map = cb.score_songs(
            liked_songs=liked_songs,
            ratings=liked_ratings,
            candidate_songs=candidate_songs,
        )

        # -- Collaborative scores --
        collab = CollaborativeRecommender(interactions=all_likes)
        collab_map = collab.score_songs(
            user_id=user_id,
            candidate_song_ids=[s.id for s in candidate_songs],
            use_user_based=False,
        )

        # -- Blend --
        scored: list[tuple[Song, float, float, float]] = []
        for song in candidate_songs:
            c_score = content_map.get(song.id, 0.0)
            cf_score = collab_map.get(song.id, 0.0)
            hybrid = alpha * c_score + (1.0 - alpha) * cf_score
            scored.append((song, hybrid, c_score, cf_score))

        scored.sort(key=lambda x: x[1], reverse=True)

        song_map = {s.id: s for s in all_songs}
        return [
            RecommendedSong(
                song=SongResponse.model_validate(song),
                score=round(hybrid, 6),
                content_score=round(c_score, 6),
                collaborative_score=round(cf_score, 6),
            )
            for song, hybrid, c_score, cf_score in scored[:top_n]
        ]

    # ------------------------------------------------------------------
    # Popularity fallback: rank by total weighted ratings in the DB
    # ------------------------------------------------------------------

    def _popularity_recommendations(
        self,
        all_songs: list[Song],
        liked_song_ids: set[int],
        top_n: int,
    ) -> list[RecommendedSong]:
        """Return most globally-liked songs (deterministic)."""
        from sqlalchemy import func
        popularity: list[tuple[int, float]] = (
            self.db.query(UserSongLike.song_id, func.avg(UserSongLike.rating).label("avg_rating"))
            .group_by(UserSongLike.song_id)
            .order_by(func.avg(UserSongLike.rating).desc())
            .all()
        )

        song_map = {s.id: s for s in all_songs}
        results: list[RecommendedSong] = []

        # Songs with interaction data first
        seen: set[int] = set()
        for song_id, avg_rating in popularity:
            if song_id in liked_song_ids or song_id not in song_map:
                continue
            norm_score = round((avg_rating - 1.0) / 4.0, 6)  # [1,5] → [0,1]
            results.append(
                RecommendedSong(
                    song=SongResponse.model_validate(song_map[song_id]),
                    score=norm_score,
                    content_score=None,
                    collaborative_score=None,
                )
            )
            seen.add(song_id)
            if len(results) >= top_n:
                break

        # Pad with any remaining songs (no interaction data → score 0)
        if len(results) < top_n:
            for song in all_songs:
                if song.id not in liked_song_ids and song.id not in seen:
                    results.append(
                        RecommendedSong(
                            song=SongResponse.model_validate(song),
                            score=0.0,
                            content_score=None,
                            collaborative_score=None,
                        )
                    )
                    if len(results) >= top_n:
                        break

        return results
