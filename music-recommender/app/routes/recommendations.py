"""
Recommendation endpoint.

  GET /recommend/{user_id}?top_n=10&alpha=0.5

Strategy selection:
  - Cold-start users (< MIN_INTERACTIONS_FOR_CF interactions) → content_only or popularity
  - Active users → hybrid (content-based + collaborative)
"""
import logging
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import User
from app.schemas import RecommendationResponse
from app.services.hybrid import HybridRecommender

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()


@router.get("/recommend/{user_id}", response_model=RecommendationResponse)
def get_recommendations(
    user_id: int,
    top_n: int = Query(default=None, ge=1, le=50, description="Number of recommendations to return"),
    alpha: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Content-based weight [0,1]. Defaults to HYBRID_ALPHA from config.",
    ),
    db: Session = Depends(get_db),
) -> RecommendationResponse:
    """
    Return personalised song recommendations for the given user.

    - **user_id**: Target user ID.
    - **top_n**: How many results to return (default from config).
    - **alpha**: Blending weight for content-based vs collaborative scores.
      1.0 = pure content-based, 0.0 = pure collaborative.
    """
    # Validate user exists
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User with id={user_id} not found.",
        )

    _top_n = top_n if top_n is not None else settings.TOP_N_RECOMMENDATIONS
    _alpha = alpha if alpha is not None else settings.HYBRID_ALPHA

    recommender = HybridRecommender(db=db)
    result = recommender.recommend(user_id=user_id, top_n=_top_n, alpha=_alpha)

    logger.info(
        "Recommendations for user_id=%d strategy=%s top_n=%d alpha=%.2f",
        user_id,
        result.strategy,
        _top_n,
        _alpha,
    )
    return result
