"""
Pydantic v2 request/response schemas.
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, EmailStr, Field, field_validator, ConfigDict


# ---------------------------------------------------------------------------
# User Schemas
# ---------------------------------------------------------------------------

class UserCreate(BaseModel):
    username: str = Field(..., min_length=2, max_length=100, examples=["alice"])
    email: EmailStr = Field(..., examples=["alice@example.com"])


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    created_at: datetime


# ---------------------------------------------------------------------------
# Song Schemas
# ---------------------------------------------------------------------------

class SongCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255, examples=["Blinding Lights"])
    artist: str = Field(..., min_length=1, max_length=255, examples=["The Weeknd"])
    genre: str = Field(..., min_length=1, max_length=100, examples=["pop"])
    mood: str = Field(..., min_length=1, max_length=100, examples=["energetic"])
    tempo: float = Field(..., gt=0, le=300, examples=[171.0])
    energy: float = Field(..., ge=0.0, le=1.0, examples=[0.73])
    danceability: float = Field(..., ge=0.0, le=1.0, examples=[0.51])
    valence: float = Field(..., ge=0.0, le=1.0, examples=[0.33])

    @field_validator("genre", "mood")
    @classmethod
    def lowercase_strip(cls, v: str) -> str:
        return v.strip().lower()


class SongResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    artist: str
    genre: str
    mood: str
    tempo: float
    energy: float
    danceability: float
    valence: float
    created_at: datetime


# ---------------------------------------------------------------------------
# Interaction / Like Schemas
# ---------------------------------------------------------------------------

class LikeCreate(BaseModel):
    rating: float = Field(default=5.0, ge=1.0, le=5.0, examples=[5.0])


class LikeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    song_id: int
    rating: float
    interacted_at: datetime


# ---------------------------------------------------------------------------
# Listening History
# ---------------------------------------------------------------------------

class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    song: SongResponse
    rating: float
    interacted_at: datetime


class UserHistoryResponse(BaseModel):
    user: UserResponse
    history: list[HistoryItem]
    total: int


# ---------------------------------------------------------------------------
# Recommendation Schemas
# ---------------------------------------------------------------------------

class RecommendedSong(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    song: SongResponse
    score: float = Field(..., ge=0.0, le=1.0, description="Normalised hybrid score")
    content_score: Optional[float] = None
    collaborative_score: Optional[float] = None


class RecommendationResponse(BaseModel):
    user_id: int
    strategy: str = Field(
        ...,
        description="Strategy used: 'hybrid', 'content_only' (cold-start), or 'popularity'",
    )
    recommendations: list[RecommendedSong]
    total: int
    alpha: float = Field(..., description="Content-based weight used in hybrid scoring")
