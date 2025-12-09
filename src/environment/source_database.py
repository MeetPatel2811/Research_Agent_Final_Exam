"""Source database for research simulation."""
from typing import Set
import numpy as np
from dataclasses import dataclass
from enum import Enum

class SourceType(Enum):
    ACADEMIC_PAPER = "academic_paper"
    NEWS_ARTICLE = "news_article"
    BLOG_POST = "blog_post"

@dataclass
class Source:
    id: int
    source_type: SourceType
    topics: Set[int]
    quality: float
    relevance_vector: np.ndarray
    access_cost: float
    
    def get_relevance_to_query(self, query_vector: np.ndarray) -> float:
        dot_product = np.dot(self.relevance_vector, query_vector)
        norm_product = np.linalg.norm(self.relevance_vector) * np.linalg.norm(query_vector)
        if norm_product == 0:
            return 0.0
        return (dot_product / norm_product + 1) / 2
    
    def get_expected_value(self, query_vector: np.ndarray) -> float:
        relevance = self.get_relevance_to_query(query_vector)
        return 0.6 * self.quality + 0.4 * relevance

class SourceDatabase:
    def __init__(self, num_sources=100, num_topics=10, embedding_dim=64, seed=None):
        self.num_sources = num_sources
        self.num_topics = num_topics
        self.embedding_dim = embedding_dim
        self.rng = np.random.RandomState(seed)
        self.sources = []
        self._generate_sources()
        self.topic_vectors = self._generate_topic_vectors()
    
    def _generate_sources(self):
        source_types = list(SourceType)
        for i in range(self.num_sources):
            source_type = self.rng.choice(source_types)
            quality = np.clip(self.rng.beta(5, 2), 0.0, 1.0)
            num_topics = self.rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2])
            topics = set(self.rng.choice(self.num_topics, size=num_topics, replace=False))
            relevance_vector = self._generate_relevance_vector(topics)
            access_cost = 0.1 + 0.3 * self.rng.random()
            source = Source(i, source_type, topics, quality, relevance_vector, access_cost)
            self.sources.append(source)
    
    def _generate_relevance_vector(self, topics):
        vector = self.rng.randn(self.embedding_dim) * 0.1
        for topic in topics:
            topic_signal = self.rng.randn(self.embedding_dim)
            topic_signal[topic % self.embedding_dim] += 2.0
            vector += topic_signal * 0.3
        return vector / np.linalg.norm(vector)
    
    def _generate_topic_vectors(self):
        topic_vectors = {}
        for topic_id in range(self.num_topics):
            vector = self.rng.randn(self.embedding_dim) * 0.5
            vector[topic_id % self.embedding_dim] += 2.0
            topic_vectors[topic_id] = vector / np.linalg.norm(vector)
        return topic_vectors
    
    def get_source(self, source_id):
        if 0 <= source_id < len(self.sources):
            return self.sources[source_id]
        return None
    
    def get_topic_vector(self, topic_id):
        return self.topic_vectors.get(topic_id, np.zeros(self.embedding_dim))
