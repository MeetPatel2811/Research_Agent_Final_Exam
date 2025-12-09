"""
Evaluation Tool

Tool for evaluating source quality and credibility.
"""

from typing import Dict, Any
import numpy as np


class EvaluationTool:
    """Tool for evaluating information sources."""
    
    def __init__(self):
        """Initialize evaluation tool."""
        self.evaluation_history = []
    
    def evaluate_source(
        self,
        source_id: int,
        source_quality: float,
        relevance: float,
        recency: float = 1.0
    ) -> Dict[str, float]:
        """
        Evaluate a source's credibility.
        
        Args:
            source_id: Source identifier
            source_quality: Inherent quality (0-1)
            relevance: Relevance to query (0-1)
            recency: Publication recency (0-1)
            
        Returns:
            Evaluation metrics
        """
        # Weighted credibility score
        credibility = (
            0.5 * source_quality +
            0.3 * relevance +
            0.2 * recency
        )
        
        # Classification
        if credibility >= 0.8:
            rating = "excellent"
        elif credibility >= 0.6:
            rating = "good"
        elif credibility >= 0.4:
            rating = "fair"
        else:
            rating = "poor"
        
        evaluation = {
            'source_id': source_id,
            'credibility': credibility,
            'rating': rating,
            'quality': source_quality,
            'relevance': relevance,
            'recency': recency
        }
        
        self.evaluation_history.append(evaluation)
        
        return evaluation
    
    def get_best_sources(self, top_k: int = 5) -> list:
        """Get top-k best evaluated sources."""
        sorted_evals = sorted(
            self.evaluation_history,
            key=lambda x: x['credibility'],
            reverse=True
        )
        return sorted_evals[:top_k]