# Music Recommendation System

A production-ready hybrid music recommendation API combining **Content-Based Filtering** and **Collaborative Filtering** (item-based), built with FastAPI, PostgreSQL, SQLAlchemy, and scikit-learn.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                  FastAPI REST API                   │
│  POST /users/   GET /songs/   GET /recommend/{id}   │
└───────────────────────┬─────────────────────────────┘
                        │
              ┌─────────▼──────────┐
              │  Hybrid Recommender │
              │  score = α·CB +     │
              │  (1-α)·CF           │
              └──────┬──────┬───────┘
                     │      │
          ┌──────────▼──┐ ┌─▼──────────────┐
          │  Content-   │ │ Collaborative  │
          │  Based      │ │ (Item-based CF)│
          │  (Cosine)   │ │ (Cosine)       │
          └─────────────┘ └────────────────┘
```

### Recommendation Strategies

| User state | Strategy | Description |
|---|---|---|
| No interactions | `popularity` | Global most-liked songs |
| < 3 interactions | `content_only` | Pure content-based similarity |
| ≥ 3 interactions | `hybrid` | Blended content + collaborative |

---

## Project Structure

```
music-recommender/
├── app/
│   ├── main.py              # FastAPI app, startup seeding
│   ├── config.py            # Settings (pydantic-settings)
│   ├── database.py          # SQLAlchemy engine + session
│   ├── models.py            # ORM models: User, Song, UserSongLike
│   ├── schemas.py           # Pydantic request/response schemas
│   ├── routes/
│   │   ├── users.py         # User CRUD + like endpoint
│   │   ├── songs.py         # Song catalog endpoints
│   │   └── recommendations.py  # /recommend/{user_id}
│   ├── services/
│   │   ├── content_based.py # Feature vectors + cosine similarity
│   │   ├── collaborative.py # Item-based & user-based CF
│   │   └── hybrid.py        # Blend + caching + fallback
│   └── utils/
│       ├── similarity.py    # Cosine similarity helpers
│       └── encoders.py      # Song → feature vector
├── data/
│   ├── sample_songs.csv     # 50 sample songs
│   └── user_history.csv     # 120+ user interactions
├── tests/
│   ├── test_api.py          # API endpoint integration tests
│   └── test_services.py     # Unit tests for services & utils
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Clone and set up the environment

```bash
git clone <repo-url>
cd music-recommender
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env – set DATABASE_URL for your PostgreSQL instance
```

### 3. Create the PostgreSQL database

```bash
psql -U postgres -c "CREATE DATABASE music_rec;"
```

> The application creates all tables automatically on startup via SQLAlchemy.
> Sample songs and user interactions are seeded from `data/` CSVs if the tables are empty.

### 4. Run the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

---

## API Reference

### Users

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/users/` | Register a new user |
| `GET`  | `/users/{id}` | Get user profile |
| `GET`  | `/users/{id}/history` | Get listening history |
| `POST` | `/users/{id}/like/{song_id}` | Like / rate a song |

#### Create user
```bash
curl -X POST http://localhost:8000/users/ \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "email": "alice@example.com"}'
```

#### Like a song
```bash
curl -X POST "http://localhost:8000/users/1/like/5" \
  -H "Content-Type: application/json" \
  -d '{"rating": 5.0}'
```

---

### Songs

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/songs/` | Add a new song |
| `GET`  | `/songs/` | List songs (filter by genre/mood) |
| `GET`  | `/songs/{id}` | Get a single song |

#### Add a song
```bash
curl -X POST http://localhost:8000/songs/ \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Midnight Rain",
    "artist": "Taylor Swift",
    "genre": "pop",
    "mood": "melancholic",
    "tempo": 108.0,
    "energy": 0.44,
    "danceability": 0.52,
    "valence": 0.27
  }'
```

---

### Recommendations

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/recommend/{user_id}` | Get personalised recommendations |

#### Get recommendations
```bash
# Default (top 10, alpha from config)
curl http://localhost:8000/recommend/1

# Custom parameters
curl "http://localhost:8000/recommend/1?top_n=5&alpha=0.7"
```

**Response example:**
```json
{
  "user_id": 1,
  "strategy": "hybrid",
  "alpha": 0.5,
  "total": 5,
  "recommendations": [
    {
      "song": {
        "id": 19,
        "title": "Levitating",
        "artist": "Dua Lipa",
        "genre": "pop",
        "mood": "happy",
        "tempo": 103.0,
        "energy": 0.76,
        "danceability": 0.77,
        "valence": 0.92
      },
      "score": 0.857,
      "content_score": 0.912,
      "collaborative_score": 0.801
    }
  ]
}
```

---

## Configuration

All settings live in `.env` (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql://...` | PostgreSQL connection string |
| `HYBRID_ALPHA` | `0.5` | Content-based weight in hybrid blend |
| `TOP_N_RECOMMENDATIONS` | `10` | Default result count |
| `MIN_INTERACTIONS_FOR_CF` | `3` | Interactions required before CF |
| `CACHE_TTL_SECONDS` | `300` | Recommendation cache TTL (seconds) |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## Feature Engineering

Each song is represented as a **33-dimensional feature vector**:

```
[genre_one_hot (17) | mood_one_hot (12) | scaled_tempo | energy | danceability | valence]
```

- **Genre** and **mood**: one-hot encoded (17 + 12 categories)
- **Tempo**: min-max scaled from [40, 300] BPM → [0, 1]
- **Energy, Danceability, Valence**: already in [0, 1]

---

## Hybrid Scoring Formula

```
final_score = α × content_score + (1 - α) × collaborative_score
```

- **α = 1.0**: Pure content-based
- **α = 0.0**: Pure collaborative
- **α = 0.5** (default): Equal blend

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Health Check

```bash
curl http://localhost:8000/health
# {"status": "ok", "service": "music-recommender"}
```
