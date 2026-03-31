"""
FastAPI application entry point.

Startup:
  - Creates all DB tables (DDL)
  - Seeds the database from CSV files if tables are empty
  - Warms up the recommendation engine cache

Run locally:
  uvicorn app.main:app --reload
"""
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings, setup_logging
from app.database import create_tables, SessionLocal
from app.routes import users, songs, recommendations

settings = get_settings()
setup_logging(settings.LOG_LEVEL)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Seeding helpers
# ---------------------------------------------------------------------------

def _seed_from_csv() -> None:
    """Load sample data from CSV files into the database if tables are empty."""
    import os
    import csv
    from app.models import Song, User, UserSongLike
    from datetime import datetime, timezone

    base_dir = os.path.dirname(os.path.dirname(__file__))
    songs_path = os.path.join(base_dir, settings.SAMPLE_SONGS_PATH)
    history_path = os.path.join(base_dir, settings.USER_HISTORY_PATH)

    db = SessionLocal()
    try:
        # --- Seed songs ---
        if db.query(Song).count() == 0 and os.path.exists(songs_path):
            logger.info("Seeding songs from %s", songs_path)
            with open(songs_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                songs_to_add = []
                for row in reader:
                    songs_to_add.append(
                        Song(
                            id=int(row["id"]),
                            title=row["title"],
                            artist=row["artist"],
                            genre=row["genre"].strip().lower(),
                            mood=row["mood"].strip().lower(),
                            tempo=float(row["tempo"]),
                            energy=float(row["energy"]),
                            danceability=float(row["danceability"]),
                            valence=float(row["valence"]),
                        )
                    )
                db.bulk_save_objects(songs_to_add)
                db.commit()
                logger.info("Seeded %d songs.", len(songs_to_add))

        # --- Seed users and interactions ---
        if db.query(User).count() == 0 and os.path.exists(history_path):
            logger.info("Seeding user history from %s", history_path)
            with open(history_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            # Collect unique user_ids
            user_ids = sorted({int(r["user_id"]) for r in rows})
            for uid in user_ids:
                db.add(User(id=uid, username=f"user_{uid}", email=f"user_{uid}@example.com"))
            db.commit()

            # Add interactions (skip if song doesn't exist)
            existing_song_ids = {s.id for s in db.query(Song.id).all()}
            seen: set[tuple[int, int]] = set()
            likes = []
            for row in rows:
                uid = int(row["user_id"])
                sid = int(row["song_id"])
                if sid not in existing_song_ids:
                    continue
                if (uid, sid) in seen:
                    continue
                seen.add((uid, sid))
                ts = datetime.fromisoformat(row["timestamp"]) if row.get("timestamp") else datetime.now(timezone.utc)
                likes.append(
                    UserSongLike(
                        user_id=uid,
                        song_id=sid,
                        rating=float(row.get("rating", 5.0)),
                        interacted_at=ts,
                    )
                )
            db.bulk_save_objects(likes)
            db.commit()
            logger.info("Seeded %d users and %d interactions.", len(user_ids), len(likes))
    except Exception as exc:
        db.rollback()
        logger.warning("Seeding failed (continuing without seed data): %s", exc)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting Music Recommendation API …")
    create_tables()
    _seed_from_csv()
    logger.info("Application ready.")
    yield
    logger.info("Shutting down Music Recommendation API.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Music Recommendation API",
    description=(
        "A production-ready hybrid music recommendation system combining "
        "content-based filtering and collaborative filtering."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS – adjust origins for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(users.router, prefix="/users", tags=["Users"])
app.include_router(songs.router, prefix="/songs", tags=["Songs"])
app.include_router(recommendations.router, tags=["Recommendations"])


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Health"])
def health_check() -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "music-recommender"})
