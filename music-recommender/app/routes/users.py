"""
User management routes.

  POST   /users/                  – Create a new user
  GET    /users/{user_id}         – Get user profile
  GET    /users/{user_id}/history – Get listening history
  POST   /users/{user_id}/like/{song_id} – Like a song (with optional rating)
"""
import logging
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User, Song, UserSongLike
from app.schemas import (
    UserCreate,
    UserResponse,
    LikeCreate,
    LikeResponse,
    UserHistoryResponse,
    HistoryItem,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_user_or_404(user_id: int, db: Session) -> User:
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User with id={user_id} not found.",
        )
    return user


def _get_song_or_404(song_id: int, db: Session) -> Song:
    song = db.query(Song).filter(Song.id == song_id).first()
    if not song:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Song with id={song_id} not found.",
        )
    return song


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, db: Session = Depends(get_db)) -> User:
    """Register a new user."""
    if db.query(User).filter(User.username == payload.username).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{payload.username}' is already taken.",
        )
    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Email '{payload.email}' is already registered.",
        )
    user = User(username=payload.username, email=payload.email)
    db.add(user)
    db.commit()
    db.refresh(user)
    logger.info("Created user id=%d username=%s", user.id, user.username)
    return user


@router.get("/{user_id}", response_model=UserResponse)
def get_user(user_id: int, db: Session = Depends(get_db)) -> User:
    """Retrieve a user by ID."""
    return _get_user_or_404(user_id, db)


@router.get("/{user_id}/history", response_model=UserHistoryResponse)
def get_user_history(user_id: int, db: Session = Depends(get_db)) -> UserHistoryResponse:
    """Return a user's full listening / like history."""
    user = _get_user_or_404(user_id, db)
    likes = (
        db.query(UserSongLike)
        .filter(UserSongLike.user_id == user_id)
        .order_by(UserSongLike.interacted_at.desc())
        .all()
    )
    history_items = [
        HistoryItem(song=like.song, rating=like.rating, interacted_at=like.interacted_at)
        for like in likes
    ]
    return UserHistoryResponse(user=user, history=history_items, total=len(history_items))


@router.post(
    "/{user_id}/like/{song_id}",
    response_model=LikeResponse,
    status_code=status.HTTP_201_CREATED,
)
def like_song(
    user_id: int,
    song_id: int,
    payload: LikeCreate = LikeCreate(),
    db: Session = Depends(get_db),
) -> UserSongLike:
    """Record that a user liked (or rated) a song.

    If the user already liked this song the rating is updated.
    """
    _get_user_or_404(user_id, db)
    _get_song_or_404(song_id, db)

    existing = (
        db.query(UserSongLike)
        .filter(UserSongLike.user_id == user_id, UserSongLike.song_id == song_id)
        .first()
    )
    if existing:
        existing.rating = payload.rating
        db.commit()
        db.refresh(existing)
        logger.info("Updated like user_id=%d song_id=%d rating=%.1f", user_id, song_id, payload.rating)
        return existing

    like = UserSongLike(user_id=user_id, song_id=song_id, rating=payload.rating)
    db.add(like)
    db.commit()
    db.refresh(like)
    logger.info("Liked song user_id=%d song_id=%d rating=%.1f", user_id, song_id, payload.rating)
    return like
