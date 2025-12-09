"""
Synthesis Tool

Tool for synthesizing information from multiple sources.
"""

from typing import List, Dict, Any
import numpy as np


class SynthesisTool:
    """Tool for information synthesis."""
    
    def __init__(self):
        """Initialize synthesis tool."""
        self.synthesis_history = []
    
    def synthesize(
        self,
        collected_sources: List[Dict[str, Any]],
        query_context: str = ""
    ) -> Dict[str, Any]:
        """
        Synthesize information from multiple sources.
        
        Args:
            collected_sources: List of source information
            query_context: Context of the original query
            
        Returns:
            Synthesis results
        """
        if not collected_sources:
            return {
                'quality': 0.0,
                'coverage': 0.0,
                'diversity': 0.0,
                'summary': "No sources to synthesize"
            }
        
        # Calculate synthesis metrics
        qualities = [s['quality'] for s in collected_sources]
        relevances = [s['relevance'] for s in collected_sources]
        
        avg_quality = np.mean(qualities)
        avg_relevance = np.mean(relevances)
        diversity = len(set(s['source_id'] for s in collected_sources))
        
        # Overall synthesis quality
        synthesis_quality = (
            0.4 * avg_quality +
            0.4 * avg_relevance +
            0.2 * min(diversity / 10.0, 1.0)
        )
        
        result = {
            'quality': synthesis_quality,
            'coverage': avg_relevance,
            'diversity': diversity,
            'num_sources': len(collected_sources),
            'avg_quality': avg_quality,
            'summary': f"Synthesized {len(collected_sources)} sources "
                      f"with quality {synthesis_quality:.2f}"
        }
        
        self.synthesis_history.append(result)
        
        return result
    
    def get_synthesis_stats(self) -> Dict[str, float]:
        """Get statistics on synthesis history."""
        if not self.synthesis_history:
            return {}
        
        qualities = [s['quality'] for s in self.synthesis_history]
        
        return {
            'mean_quality': np.mean(qualities),
            'std_quality': np.std(qualities),
            'max_quality': np.max(qualities),
            'total_syntheses': len(self.synthesis_history)
        }