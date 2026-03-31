"""
Song management routes.

  POST  /songs/     – Add a new song
  GET   /songs/     – List all songs (with optional genre/mood filters)
  GET   /songs/{id} – Get a single song
"""
import logging
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Song
from app.schemas import SongCreate, SongResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/", response_model=SongResponse, status_code=status.HTTP_201_CREATED)
def create_song(payload: SongCreate, db: Session = Depends(get_db)) -> Song:
    """Add a new song to the catalog."""
    song = Song(
        title=payload.title,
        artist=payload.artist,
        genre=payload.genre,
        mood=payload.mood,
        tempo=payload.tempo,
        energy=payload.energy,
        danceability=payload.danceability,
        valence=payload.valence,
    )
    db.add(song)
    db.commit()
    db.refresh(song)
    logger.info("Added song id=%d title=%r artist=%r", song.id, song.title, song.artist)
    return song


@router.get("/", response_model=list[SongResponse])
def list_songs(
    genre: Optional[str] = Query(default=None, description="Filter by genre (case-insensitive)"),
    mood: Optional[str] = Query(default=None, description="Filter by mood (case-insensitive)"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[Song]:
    """List songs, optionally filtered by genre and/or mood."""
    query = db.query(Song)
    if genre:
        query = query.filter(Song.genre == genre.strip().lower())
    if mood:
        query = query.filter(Song.mood == mood.strip().lower())
    return query.order_by(Song.id).offset(offset).limit(limit).all()


@router.get("/{song_id}", response_model=SongResponse)
def get_song(song_id: int, db: Session = Depends(get_db)) -> Song:
    """Retrieve a single song by ID."""
    song = db.query(Song).filter(Song.id == song_id).first()
    if not song:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Song with id={song_id} not found.",
        )
    return song
