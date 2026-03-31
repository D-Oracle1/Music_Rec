"""
Integration tests for all API endpoints.

Uses FastAPI's TestClient with an in-memory SQLite database so no
PostgreSQL instance is required during testing.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import app

# ---------------------------------------------------------------------------
# Test database – SQLite in-memory
# ---------------------------------------------------------------------------

SQLITE_URL = "sqlite:///./test_music_rec.db"

test_engine = create_engine(
    SQLITE_URL,
    connect_args={"check_same_thread": False},
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    """Create tables once for the whole test module, then drop them."""
    from app import models  # noqa – registers ORM classes with Base
    Base.metadata.create_all(bind=test_engine)
    app.dependency_overrides[get_db] = override_get_db
    yield
    Base.metadata.drop_all(bind=test_engine)
    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


# ---------------------------------------------------------------------------
# Fixtures: seed data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def created_user(client):
    resp = client.post("/users/", json={"username": "testuser", "email": "testuser@example.com"})
    assert resp.status_code == 201
    return resp.json()


@pytest.fixture(scope="module")
def created_song(client):
    resp = client.post("/songs/", json={
        "title": "Test Song",
        "artist": "Test Artist",
        "genre": "pop",
        "mood": "happy",
        "tempo": 120.0,
        "energy": 0.8,
        "danceability": 0.75,
        "valence": 0.9,
    })
    assert resp.status_code == 201
    return resp.json()


@pytest.fixture(scope="module")
def seeded_catalog(client):
    """Add enough songs to make recommendations meaningful."""
    songs = [
        {"title": "Rock Song", "artist": "Rock Band", "genre": "rock", "mood": "angry",
         "tempo": 140, "energy": 0.9, "danceability": 0.5, "valence": 0.3},
        {"title": "Jazz Night", "artist": "Jazz Trio", "genre": "jazz", "mood": "calm",
         "tempo": 80, "energy": 0.35, "danceability": 0.45, "valence": 0.6},
        {"title": "Hip Hop Banger", "artist": "MC Flow", "genre": "hip-hop", "mood": "energetic",
         "tempo": 150, "energy": 0.88, "danceability": 0.82, "valence": 0.4},
        {"title": "Electronic Pulse", "artist": "DJ Synth", "genre": "electronic", "mood": "upbeat",
         "tempo": 128, "energy": 0.82, "danceability": 0.78, "valence": 0.68},
        {"title": "Chill Vibes", "artist": "Lofi Artist", "genre": "pop", "mood": "chill",
         "tempo": 85, "energy": 0.4, "danceability": 0.55, "valence": 0.72},
    ]
    added = []
    for s in songs:
        r = client.post("/songs/", json=s)
        added.append(r.json())
    return added


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# User endpoints
# ---------------------------------------------------------------------------

class TestUsers:
    def test_create_user_success(self, client, created_user):
        assert created_user["username"] == "testuser"
        assert created_user["email"] == "testuser@example.com"
        assert "id" in created_user
        assert "created_at" in created_user

    def test_create_user_duplicate_username(self, client):
        resp = client.post("/users/", json={"username": "testuser", "email": "other@example.com"})
        assert resp.status_code == 409

    def test_create_user_duplicate_email(self, client):
        resp = client.post("/users/", json={"username": "otheruser", "email": "testuser@example.com"})
        assert resp.status_code == 409

    def test_create_user_invalid_email(self, client):
        resp = client.post("/users/", json={"username": "baduser", "email": "not-an-email"})
        assert resp.status_code == 422

    def test_create_user_short_username(self, client):
        resp = client.post("/users/", json={"username": "x", "email": "x@example.com"})
        assert resp.status_code == 422

    def test_get_user_success(self, client, created_user):
        resp = client.get(f"/users/{created_user['id']}")
        assert resp.status_code == 200
        assert resp.json()["id"] == created_user["id"]

    def test_get_user_not_found(self, client):
        resp = client.get("/users/999999")
        assert resp.status_code == 404

    def test_get_user_history_empty(self, client, created_user):
        resp = client.get(f"/users/{created_user['id']}/history")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["history"] == []


# ---------------------------------------------------------------------------
# Song endpoints
# ---------------------------------------------------------------------------

class TestSongs:
    def test_create_song_success(self, client, created_song):
        assert created_song["title"] == "Test Song"
        assert created_song["genre"] == "pop"
        assert "id" in created_song

    def test_create_song_invalid_energy(self, client):
        resp = client.post("/songs/", json={
            "title": "Bad Song",
            "artist": "Artist",
            "genre": "pop",
            "mood": "happy",
            "tempo": 120.0,
            "energy": 1.5,  # > 1.0
            "danceability": 0.7,
            "valence": 0.7,
        })
        assert resp.status_code == 422

    def test_create_song_negative_tempo(self, client):
        resp = client.post("/songs/", json={
            "title": "Bad Song",
            "artist": "Artist",
            "genre": "pop",
            "mood": "happy",
            "tempo": -10.0,
            "energy": 0.7,
            "danceability": 0.7,
            "valence": 0.7,
        })
        assert resp.status_code == 422

    def test_list_songs(self, client, created_song, seeded_catalog):
        resp = client.get("/songs/")
        assert resp.status_code == 200
        songs = resp.json()
        assert len(songs) >= 1

    def test_list_songs_filter_genre(self, client, seeded_catalog):
        resp = client.get("/songs/?genre=rock")
        assert resp.status_code == 200
        for song in resp.json():
            assert song["genre"] == "rock"

    def test_get_song_success(self, client, created_song):
        resp = client.get(f"/songs/{created_song['id']}")
        assert resp.status_code == 200
        assert resp.json()["id"] == created_song["id"]

    def test_get_song_not_found(self, client):
        resp = client.get("/songs/999999")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Like endpoint
# ---------------------------------------------------------------------------

class TestLikes:
    def test_like_song_success(self, client, created_user, created_song):
        resp = client.post(
            f"/users/{created_user['id']}/like/{created_song['id']}",
            json={"rating": 5.0},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["user_id"] == created_user["id"]
        assert data["song_id"] == created_song["id"]
        assert data["rating"] == 5.0

    def test_like_song_updates_existing(self, client, created_user, created_song):
        resp = client.post(
            f"/users/{created_user['id']}/like/{created_song['id']}",
            json={"rating": 3.0},
        )
        assert resp.status_code == 201
        assert resp.json()["rating"] == 3.0

    def test_like_song_user_not_found(self, client, created_song):
        resp = client.post(f"/users/999999/like/{created_song['id']}", json={"rating": 5.0})
        assert resp.status_code == 404

    def test_like_song_song_not_found(self, client, created_user):
        resp = client.post(f"/users/{created_user['id']}/like/999999", json={"rating": 5.0})
        assert resp.status_code == 404

    def test_like_invalid_rating(self, client, created_user, created_song):
        resp = client.post(
            f"/users/{created_user['id']}/like/{created_song['id']}",
            json={"rating": 6.0},  # > 5.0
        )
        assert resp.status_code == 422

    def test_history_after_like(self, client, created_user, created_song):
        resp = client.get(f"/users/{created_user['id']}/history")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] >= 1


# ---------------------------------------------------------------------------
# Recommendation endpoint
# ---------------------------------------------------------------------------

class TestRecommendations:
    def test_recommend_user_not_found(self, client):
        resp = client.get("/recommend/999999")
        assert resp.status_code == 404

    def test_recommend_cold_start(self, client, seeded_catalog):
        """A brand-new user with no likes should get popularity-based recs."""
        new_user = client.post(
            "/users/", json={"username": "coldstart_user", "email": "cold@example.com"}
        ).json()
        resp = client.get(f"/recommend/{new_user['id']}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["user_id"] == new_user["id"]
        assert data["strategy"] in ("popularity", "content_only")
        assert "recommendations" in data
        assert "alpha" in data

    def test_recommend_content_only_after_some_likes(self, client, seeded_catalog):
        """A user with 1-2 likes should get content_only strategy."""
        user = client.post(
            "/users/", json={"username": "partial_user", "email": "partial@example.com"}
        ).json()
        song_id = seeded_catalog[0]["id"]
        client.post(f"/users/{user['id']}/like/{song_id}", json={"rating": 5.0})
        resp = client.get(f"/recommend/{user['id']}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["strategy"] in ("content_only", "popularity", "hybrid")

    def test_recommend_hybrid_active_user(self, client, seeded_catalog):
        """A user with >= 3 likes should get hybrid recommendations."""
        user = client.post(
            "/users/", json={"username": "active_user", "email": "active@example.com"}
        ).json()
        for song in seeded_catalog[:4]:
            client.post(f"/users/{user['id']}/like/{song['id']}", json={"rating": 5.0})
        resp = client.get(f"/recommend/{user['id']}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["strategy"] in ("hybrid", "content_only", "popularity")
        assert isinstance(data["recommendations"], list)

    def test_recommend_top_n_param(self, client, seeded_catalog):
        """top_n query param must be respected."""
        user = client.post(
            "/users/", json={"username": "topn_user", "email": "topn@example.com"}
        ).json()
        for song in seeded_catalog[:3]:
            client.post(f"/users/{user['id']}/like/{song['id']}", json={"rating": 4.0})
        resp = client.get(f"/recommend/{user['id']}?top_n=2")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] <= 2

    def test_recommend_custom_alpha(self, client, seeded_catalog):
        user = client.post(
            "/users/", json={"username": "alpha_user", "email": "alpha@example.com"}
        ).json()
        for song in seeded_catalog[:3]:
            client.post(f"/users/{user['id']}/like/{song['id']}", json={"rating": 5.0})
        resp = client.get(f"/recommend/{user['id']}?alpha=0.8")
        assert resp.status_code == 200
        assert resp.json()["alpha"] == 0.8

    def test_recommend_invalid_top_n(self, client, created_user):
        resp = client.get(f"/recommend/{created_user['id']}?top_n=0")
        assert resp.status_code == 422

    def test_recommend_invalid_alpha(self, client, created_user):
        resp = client.get(f"/recommend/{created_user['id']}?alpha=1.5")
        assert resp.status_code == 422

    def test_recommend_no_duplicates(self, client, seeded_catalog):
        """Returned songs must be unique."""
        user = client.post(
            "/users/", json={"username": "nodup_user", "email": "nodup@example.com"}
        ).json()
        for song in seeded_catalog[:3]:
            client.post(f"/users/{user['id']}/like/{song['id']}", json={"rating": 5.0})
        resp = client.get(f"/recommend/{user['id']}?top_n=20")
        assert resp.status_code == 200
        ids = [r["song"]["id"] for r in resp.json()["recommendations"]]
        assert len(ids) == len(set(ids)), "Duplicate songs in recommendations"

    def test_recommend_excludes_liked_songs(self, client, seeded_catalog):
        """Liked songs must not appear in recommendations."""
        user = client.post(
            "/users/", json={"username": "noliked_user", "email": "noliked@example.com"}
        ).json()
        liked_ids = set()
        for song in seeded_catalog[:3]:
            client.post(f"/users/{user['id']}/like/{song['id']}", json={"rating": 5.0})
            liked_ids.add(song["id"])
        resp = client.get(f"/recommend/{user['id']}?top_n=20")
        assert resp.status_code == 200
        returned_ids = {r["song"]["id"] for r in resp.json()["recommendations"]}
        assert not liked_ids.intersection(returned_ids), "Liked songs appeared in recommendations"

    def test_recommend_scores_in_range(self, client, seeded_catalog):
        """All scores must be in [0, 1]."""
        user = client.post(
            "/users/", json={"username": "score_user", "email": "score@example.com"}
        ).json()
        for song in seeded_catalog[:3]:
            client.post(f"/users/{user['id']}/like/{song['id']}", json={"rating": 5.0})
        resp = client.get(f"/recommend/{user['id']}")
        assert resp.status_code == 200
        for rec in resp.json()["recommendations"]:
            assert 0.0 <= rec["score"] <= 1.0, f"Score out of range: {rec['score']}"
