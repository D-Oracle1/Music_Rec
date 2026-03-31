"""
Feature-engineering utilities for song metadata.

Transforms raw Song ORM objects into numeric feature vectors suitable
for cosine-similarity computation.

Pipeline:
  1. One-hot encode `genre`  (known categories defined in GENRES)
  2. One-hot encode `mood`   (known categories defined in MOODS)
  3. Min-max scale `tempo`   (range 0–300 BPM → [0, 1])
  4. Pass through `energy`, `danceability`, `valence` (already [0, 1])

Unknown genres / moods are mapped to an all-zeros one-hot vector
so the encoder degrades gracefully with new data.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from app.models import Song

# ---------------------------------------------------------------------------
# Vocabulary – extend as needed; order matters (determines vector layout)
# ---------------------------------------------------------------------------

GENRES: list[str] = [
    "pop", "rock", "hip-hop", "r&b", "jazz", "classical",
    "electronic", "country", "metal", "indie", "soul", "reggae",
    "blues", "folk", "latin", "punk", "alternative",
]

MOODS: list[str] = [
    "happy", "sad", "energetic", "calm", "romantic", "angry",
    "melancholic", "upbeat", "chill", "dark", "nostalgic", "motivational",
]

TEMPO_MIN: float = 40.0
TEMPO_MAX: float = 300.0


def _one_hot(value: str, vocab: list[str]) -> NDArray[np.float64]:
    vec = np.zeros(len(vocab), dtype=np.float64)
    try:
        idx = vocab.index(value.strip().lower())
        vec[idx] = 1.0
    except ValueError:
        pass  # unknown category → all zeros
    return vec


def _scale_tempo(tempo: float) -> float:
    return float(np.clip((tempo - TEMPO_MIN) / (TEMPO_MAX - TEMPO_MIN), 0.0, 1.0))


def song_to_vector(song: "Song") -> NDArray[np.float64]:
    """
    Convert a single Song ORM instance into a 1-D feature vector.

    Layout: [genre_one_hot | mood_one_hot | scaled_tempo | energy | danceability | valence]
    Dimension = len(GENRES) + len(MOODS) + 4  (currently 17 + 12 + 4 = 33)
    """
    genre_vec = _one_hot(song.genre, GENRES)
    mood_vec = _one_hot(song.mood, MOODS)
    numerical = np.array(
        [_scale_tempo(song.tempo), song.energy, song.danceability, song.valence],
        dtype=np.float64,
    )
    return np.concatenate([genre_vec, mood_vec, numerical])


def songs_to_matrix(songs: Sequence["Song"]) -> NDArray[np.float64]:
    """
    Convert a sequence of Song instances into a 2-D feature matrix.

    Returns shape (n_songs, feature_dim).
    """
    if not songs:
        return np.empty((0, len(GENRES) + len(MOODS) + 4), dtype=np.float64)
    return np.vstack([song_to_vector(s) for s in songs])


def feature_dim() -> int:
    """Return the total number of features in each song vector."""
    return len(GENRES) + len(MOODS) + 4
