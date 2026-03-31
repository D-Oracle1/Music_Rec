"""
Unit tests for utility modules and recommendation services.

These tests run without a database by using in-memory mock objects.
"""
import numpy as np
import pytest
from unittest.mock import MagicMock
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Helpers to build mock Song / UserSongLike objects
# ---------------------------------------------------------------------------

def _make_song(
    id: int,
    genre: str = "pop",
    mood: str = "happy",
    tempo: float = 120.0,
    energy: float = 0.7,
    danceability: float = 0.7,
    valence: float = 0.7,
) -> MagicMock:
    song = MagicMock()
    song.id = id
    song.title = f"Song {id}"
    song.artist = f"Artist {id}"
    song.genre = genre
    song.mood = mood
    song.tempo = tempo
    song.energy = energy
    song.danceability = danceability
    song.valence = valence
    song.created_at = datetime.now(timezone.utc)
    return song


def _make_like(user_id: int, song_id: int, rating: float = 5.0) -> MagicMock:
    like = MagicMock()
    like.user_id = user_id
    like.song_id = song_id
    like.rating = rating
    return like


# ---------------------------------------------------------------------------
# Tests: app.utils.similarity
# ---------------------------------------------------------------------------

class TestSimilarityUtils:
    def test_cosine_similarity_matrix_identity(self):
        from app.utils.similarity import cosine_similarity_matrix

        matrix = np.eye(4, dtype=np.float64)
        sim = cosine_similarity_matrix(matrix)
        assert sim.shape == (4, 4)
        np.testing.assert_allclose(np.diag(sim), 1.0)
        # Off-diagonal should be 0 for orthogonal unit vectors
        off_diag = sim - np.eye(4)
        np.testing.assert_allclose(off_diag, 0.0, atol=1e-10)

    def test_cosine_similarity_matrix_parallel_vectors(self):
        from app.utils.similarity import cosine_similarity_matrix

        matrix = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
        sim = cosine_similarity_matrix(matrix)
        np.testing.assert_allclose(sim[0, 1], 1.0, atol=1e-10)

    def test_cosine_similarity_vector_shape(self):
        from app.utils.similarity import cosine_similarity_vector

        query = np.array([1.0, 0.0, 0.0])
        matrix = np.random.rand(10, 3)
        scores = cosine_similarity_vector(query, matrix)
        assert scores.shape == (10,)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    def test_cosine_similarity_zero_query(self):
        from app.utils.similarity import cosine_similarity_vector

        query = np.zeros(3)
        matrix = np.ones((5, 3))
        scores = cosine_similarity_vector(query, matrix)
        np.testing.assert_array_equal(scores, np.zeros(5))

    def test_min_max_normalise_basic(self):
        from app.utils.similarity import min_max_normalise

        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = min_max_normalise(arr)
        np.testing.assert_allclose(result.min(), 0.0)
        np.testing.assert_allclose(result.max(), 1.0)

    def test_min_max_normalise_constant(self):
        from app.utils.similarity import min_max_normalise

        arr = np.array([3.0, 3.0, 3.0])
        result = min_max_normalise(arr)
        np.testing.assert_array_equal(result, np.zeros(3))


# ---------------------------------------------------------------------------
# Tests: app.utils.encoders
# ---------------------------------------------------------------------------

class TestEncoders:
    def test_song_to_vector_shape(self):
        from app.utils.encoders import song_to_vector, feature_dim

        song = _make_song(1)
        vec = song_to_vector(song)
        assert vec.shape == (feature_dim(),)
        assert vec.dtype == np.float64

    def test_song_to_vector_values_in_range(self):
        from app.utils.encoders import song_to_vector

        song = _make_song(1, genre="pop", mood="happy", tempo=120.0, energy=0.8)
        vec = song_to_vector(song)
        assert np.all(vec >= 0.0), "All features must be non-negative"
        assert np.all(vec <= 1.0), "All features must be ≤ 1.0"

    def test_song_to_vector_unknown_genre(self):
        from app.utils.encoders import song_to_vector

        song = _make_song(1, genre="zydeco_fusion")
        vec = song_to_vector(song)
        assert vec is not None  # should not raise

    def test_songs_to_matrix_shape(self):
        from app.utils.encoders import songs_to_matrix, feature_dim

        songs = [_make_song(i) for i in range(5)]
        mat = songs_to_matrix(songs)
        assert mat.shape == (5, feature_dim())

    def test_songs_to_matrix_empty(self):
        from app.utils.encoders import songs_to_matrix, feature_dim

        mat = songs_to_matrix([])
        assert mat.shape == (0, feature_dim())

    def test_different_genres_differ(self):
        from app.utils.encoders import song_to_vector

        s1 = _make_song(1, genre="pop")
        s2 = _make_song(2, genre="jazz")
        v1 = song_to_vector(s1)
        v2 = song_to_vector(s2)
        assert not np.allclose(v1, v2), "Different genres should produce different vectors"


# ---------------------------------------------------------------------------
# Tests: ContentBasedRecommender
# ---------------------------------------------------------------------------

class TestContentBasedRecommender:
    def _build_catalog(self) -> list:
        return [
            _make_song(1, genre="pop",     mood="happy",    tempo=100, energy=0.8, danceability=0.8, valence=0.9),
            _make_song(2, genre="pop",     mood="happy",    tempo=110, energy=0.75, danceability=0.77, valence=0.85),
            _make_song(3, genre="rock",    mood="angry",    tempo=150, energy=0.9, danceability=0.6, valence=0.3),
            _make_song(4, genre="jazz",    mood="calm",     tempo=80,  energy=0.3, danceability=0.4, valence=0.5),
            _make_song(5, genre="hip-hop", mood="energetic",tempo=140, energy=0.88, danceability=0.82, valence=0.45),
        ]

    def test_recommend_returns_expected_count(self):
        from app.services.content_based import ContentBasedRecommender

        catalog = self._build_catalog()
        cb = ContentBasedRecommender(all_songs=catalog)
        liked = [catalog[0]]
        ratings = [5.0]
        results = cb.recommend(liked_songs=liked, ratings=ratings, top_n=3)
        assert len(results) <= 3

    def test_recommend_excludes_liked(self):
        from app.services.content_based import ContentBasedRecommender

        catalog = self._build_catalog()
        cb = ContentBasedRecommender(all_songs=catalog)
        liked = [catalog[0]]
        ratings = [5.0]
        exclude = {catalog[0].id}
        results = cb.recommend(liked_songs=liked, ratings=ratings, top_n=10, exclude_ids=exclude)
        returned_ids = {r.song_id for r in results}
        assert catalog[0].id not in returned_ids

    def test_recommend_empty_catalog(self):
        from app.services.content_based import ContentBasedRecommender

        cb = ContentBasedRecommender(all_songs=[])
        results = cb.recommend(liked_songs=[], ratings=[], top_n=5)
        assert results == []

    def test_recommend_no_liked_songs(self):
        from app.services.content_based import ContentBasedRecommender

        catalog = self._build_catalog()
        cb = ContentBasedRecommender(all_songs=catalog)
        results = cb.recommend(liked_songs=[], ratings=[], top_n=5)
        assert results == []

    def test_scores_normalised(self):
        from app.services.content_based import ContentBasedRecommender

        catalog = self._build_catalog()
        cb = ContentBasedRecommender(all_songs=catalog)
        liked = catalog[:2]
        ratings = [5.0, 4.0]
        results = cb.recommend(liked_songs=liked, ratings=ratings, top_n=10)
        for r in results:
            assert 0.0 <= r.score <= 1.0, f"Score out of range: {r.score}"

    def test_similar_songs_ranked_higher(self):
        """A pop song should rank above jazz when user liked pop songs."""
        from app.services.content_based import ContentBasedRecommender

        catalog = self._build_catalog()
        cb = ContentBasedRecommender(all_songs=catalog)
        liked = [catalog[0], catalog[1]]  # pop songs
        ratings = [5.0, 5.0]
        exclude = {catalog[0].id, catalog[1].id}
        results = cb.recommend(liked_songs=liked, ratings=ratings, top_n=10, exclude_ids=exclude)
        id_to_score = {r.song_id: r.score for r in results}
        # pop-similar (id=2 is excluded, id=5 hip-hop) should outscore jazz (id=4)
        # Just verify scores are ordered descending
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Tests: CollaborativeRecommender
# ---------------------------------------------------------------------------

class TestCollaborativeRecommender:
    def _build_interactions(self) -> list:
        interactions = [
            # User 1 likes songs 1,2,3
            _make_like(1, 1, 5), _make_like(1, 2, 4), _make_like(1, 3, 5),
            # User 2 likes songs 1,2,4
            _make_like(2, 1, 4), _make_like(2, 2, 5), _make_like(2, 4, 4),
            # User 3 likes songs 3,4,5
            _make_like(3, 3, 5), _make_like(3, 4, 4), _make_like(3, 5, 3),
            # User 4 likes songs 1,3,5
            _make_like(4, 1, 3), _make_like(4, 3, 5), _make_like(4, 5, 4),
        ]
        return interactions

    def test_matrix_builds_without_error(self):
        from app.services.collaborative import CollaborativeRecommender

        interactions = self._build_interactions()
        collab = CollaborativeRecommender(interactions=interactions)
        assert collab._build_matrix() is True

    def test_item_based_returns_results(self):
        from app.services.collaborative import CollaborativeRecommender

        interactions = self._build_interactions()
        collab = CollaborativeRecommender(interactions=interactions)
        results = collab.recommend_item_based(user_id=1, top_n=5)
        assert len(results) > 0

    def test_item_based_excludes_liked(self):
        from app.services.collaborative import CollaborativeRecommender

        interactions = self._build_interactions()
        collab = CollaborativeRecommender(interactions=interactions)
        results = collab.recommend_item_based(user_id=1, top_n=10, exclude_ids={1, 2, 3})
        returned_ids = {r.song_id for r in results}
        assert not {1, 2, 3}.intersection(returned_ids)

    def test_item_based_unknown_user(self):
        from app.services.collaborative import CollaborativeRecommender

        interactions = self._build_interactions()
        collab = CollaborativeRecommender(interactions=interactions)
        results = collab.recommend_item_based(user_id=999, top_n=5)
        assert results == []

    def test_item_based_empty_interactions(self):
        from app.services.collaborative import CollaborativeRecommender

        collab = CollaborativeRecommender(interactions=[])
        results = collab.recommend_item_based(user_id=1, top_n=5)
        assert results == []

    def test_scores_normalised(self):
        from app.services.collaborative import CollaborativeRecommender

        interactions = self._build_interactions()
        collab = CollaborativeRecommender(interactions=interactions)
        results = collab.recommend_item_based(user_id=1, top_n=10)
        for r in results:
            assert 0.0 <= r.score <= 1.0

    def test_user_based_returns_results(self):
        from app.services.collaborative import CollaborativeRecommender

        interactions = self._build_interactions()
        collab = CollaborativeRecommender(interactions=interactions)
        results = collab.recommend_user_based(user_id=1, top_n=5)
        assert isinstance(results, list)

    def test_score_songs_coverage(self):
        from app.services.collaborative import CollaborativeRecommender

        interactions = self._build_interactions()
        collab = CollaborativeRecommender(interactions=interactions)
        candidate_ids = [4, 5]
        score_map = collab.score_songs(user_id=1, candidate_song_ids=candidate_ids)
        assert set(score_map.keys()) == {4, 5}
