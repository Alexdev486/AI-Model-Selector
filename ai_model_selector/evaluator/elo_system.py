"""ELO rating system for models."""
from dataclasses import dataclass, field
from typing import Any
import math


@dataclass
class ModelRating:
    """ELO rating for a model."""
    model_id: str
    rating: float = 1500.0
    games_played: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    
    @property
    def win_rate(self) -> float:
        if self.games_played == 0:
            return 0.0
        return self.wins / self.games_played


class EloSystem:
    """
    ELO rating system for ranking models.
    
    Based on chess ELO, adapted for LLM comparison.
    """
    
    def __init__(
        self,
        initial_rating: float = 1500.0,
        k_factor: float = 32.0,
    ):
        self.initial_rating = initial_rating
        self.k_factor = k_factor
        self.ratings: dict[str, ModelRating] = {}
    
    def get_rating(self, model_id: str) -> ModelRating:
        """Get or create rating for a model."""
        if model_id not in self.ratings:
            self.ratings[model_id] = ModelRating(model_id, self.initial_rating)
        return self.ratings[model_id]
    
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """Calculate expected score for player A against player B."""
        return 1 / (1 + math.pow(10, (rating_b - rating_a) / 400))
    
    def update_ratings(
        self,
        winner_id: str,
        loser_id: str,
        is_draw: bool = False,
    ) -> tuple[float, float]:
        """
        Update ratings after a comparison.
        
        Args:
            winner_id: Model that won (or first model if draw)
            loser_id: Model that lost (or second model if draw)
            is_draw: Whether the result was a draw
            
        Returns:
            Tuple of (winner_delta, loser_delta)
        """
        winner = self.get_rating(winner_id)
        loser = self.get_rating(loser_id)
        
        # Calculate expected scores
        expected_winner = self.expected_score(winner.rating, loser.rating)
        expected_loser = self.expected_score(loser.rating, winner.rating)
        
        # Actual scores
        if is_draw:
            actual_winner = 0.5
            actual_loser = 0.5
        else:
            actual_winner = 1.0
            actual_loser = 0.0
        
        # Calculate rating changes
        winner_delta = self.k_factor * (actual_winner - expected_winner)
        loser_delta = self.k_factor * (actual_loser - expected_loser)
        
        # Apply changes
        winner.rating += winner_delta
        loser.rating += loser_delta
        
        # Update stats
        winner.games_played += 1
        loser.games_played += 1
        
        if is_draw:
            winner.draws += 1
            loser.draws += 1
        else:
            winner.wins += 1
            loser.losses += 1
        
        return winner_delta, loser_delta
    
    def update_from_quality_scores(
        self,
        models_scores: list[tuple[str, float]],
    ) -> dict[str, float]:
        """
        Update ratings based on quality scores from same task.
        
        Compares all pairs and updates ratings.
        
        Args:
            models_scores: List of (model_id, quality_score) tuples
            
        Returns:
            Dict of model_id → rating delta
        """
        if len(models_scores) < 2:
            return {}
        
        deltas: dict[str, float] = {m: 0.0 for m, _ in models_scores}
        
        # Compare all pairs
        for i, (model_a, score_a) in enumerate(models_scores):
            for model_b, score_b in models_scores[i+1:]:
                if abs(score_a - score_b) < 0.05:
                    # Draw if scores are very close
                    d_a, d_b = self.update_ratings(model_a, model_b, is_draw=True)
                elif score_a > score_b:
                    d_a, d_b = self.update_ratings(model_a, model_b)
                else:
                    d_b, d_a = self.update_ratings(model_b, model_a)
                
                deltas[model_a] += d_a
                deltas[model_b] += d_b
        
        return deltas
    
    def get_leaderboard(self) -> list[ModelRating]:
        """Get models sorted by rating descending."""
        return sorted(
            self.ratings.values(),
            key=lambda r: r.rating,
            reverse=True
        )
    
    def export_ratings(self) -> dict[str, dict[str, Any]]:
        """Export all ratings as dict."""
        return {
            model_id: {
                'rating': rating.rating,
                'games_played': rating.games_played,
                'wins': rating.wins,
                'losses': rating.losses,
                'draws': rating.draws,
                'win_rate': rating.win_rate,
            }
            for model_id, rating in self.ratings.items()
        }
    
    def import_ratings(self, data: dict[str, dict[str, Any]]) -> None:
        """Import ratings from dict."""
        for model_id, values in data.items():
            self.ratings[model_id] = ModelRating(
                model_id=model_id,
                rating=values.get('rating', self.initial_rating),
                games_played=values.get('games_played', 0),
                wins=values.get('wins', 0),
                losses=values.get('losses', 0),
                draws=values.get('draws', 0),
            )
