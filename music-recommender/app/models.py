"""
SQLAlchemy ORM models for Users, Songs, and User-Song interactions.
"""
from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Float, DateTime,
    ForeignKey, UniqueConstraint, Text, CheckConstraint,
)
from sqlalchemy.orm import relationship

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    likes = relationship("UserSongLike", back_populates="user", cascade="all, delete-orphan")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<User id={self.id} username={self.username!r}>"


class Song(Base):
    __tablename__ = "songs"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False, index=True)
    artist = Column(String(255), nullable=False, index=True)
    genre = Column(String(100), nullable=False, index=True)
    mood = Column(String(100), nullable=False)

    # Numerical audio features – all in [0.0, 1.0] except tempo (BPM)
    tempo = Column(Float, nullable=False)          # BPM, typically 60–200
    energy = Column(Float, nullable=False)         # 0.0 – 1.0
    danceability = Column(Float, nullable=False)   # 0.0 – 1.0
    valence = Column(Float, nullable=False)        # 0.0 – 1.0 (musical positiveness)

    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    likes = relationship("UserSongLike", back_populates="song", cascade="all, delete-orphan")

    __table_args__ = (
        CheckConstraint("energy >= 0.0 AND energy <= 1.0", name="ck_song_energy"),
        CheckConstraint("danceability >= 0.0 AND danceability <= 1.0", name="ck_song_danceability"),
        CheckConstraint("valence >= 0.0 AND valence <= 1.0", name="ck_song_valence"),
        CheckConstraint("tempo > 0", name="ck_song_tempo"),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Song id={self.id} title={self.title!r} artist={self.artist!r}>"


class UserSongLike(Base):
    """
    Represents a user's explicit interaction (like / rating) with a song.
    Rating is on a 1–5 scale; defaults to 5 when a user simply 'likes' a song.
    """
    __tablename__ = "user_song_likes"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    song_id = Column(Integer, ForeignKey("songs.id", ondelete="CASCADE"), nullable=False, index=True)
    rating = Column(Float, nullable=False, default=5.0)
    interacted_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    user = relationship("User", back_populates="likes")
    song = relationship("Song", back_populates="likes")

    __table_args__ = (
        UniqueConstraint("user_id", "song_id", name="uq_user_song"),
        CheckConstraint("rating >= 1.0 AND rating <= 5.0", name="ck_like_rating"),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<UserSongLike user_id={self.user_id} song_id={self.song_id} rating={self.rating}>"
