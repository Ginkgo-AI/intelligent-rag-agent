"""
Query Analysis Module for Intelligent RAG Agent

This module provides comprehensive query analysis capabilities including:
- Complexity assessment
- Entity extraction  
- Query type classification
- Technical domain detection
- Intent analysis
"""

import re
import math
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from config import QUERY_ANALYSIS_CONFIG

try:
    import spacy
    import textstat
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:
    print("Warning: Some optional dependencies not available. Install with: pip install spacy textstat scikit-learn")
    spacy = textstat = TfidfVectorizer = None

@dataclass
class QueryFeatures:
    """Structured representation of query features"""
    complexity_score: float
    entities: List[str]
    query_type: str
    technical_domains: List[str]
    intent: str
    length: int
    readability_score: float
    has_comparatives: bool
    has_conjunctions: bool
    confidence: float

class QueryAnalyzer:
    """
    Advanced query analyzer that extracts features for strategy selection
    """
    
    def __init__(self):
        self.config = QUERY_ANALYSIS_CONFIG
        self.technical_keywords = self._load_technical_keywords()
        self.comparative_patterns = [
            r'\b(compare|versus|vs|difference|contrast|better|worse|prefer)\b',
            r'\b(than|against|relative to|in comparison)\b'
        ]
        self.question_patterns = {
            'factual': [r'\bwhat is\b', r'\bdefine\b', r'\bexplain\b'],
            'procedural': [r'\bhow to\b', r'\bsteps\b', r'\bprocess\b'],
            'comparative': [r'\bcompare\b', r'\bversus\b', r'\bwhich is better\b'],
            'analytical': [r'\banalyze\b', r'\bevaluate\b', r'\bassess\b'],
            'causal': [r'\bwhy\b', r'\breason\b', r'\bcause\b', r'\beffect\b']
        }
        
        # Initialize spacy if available
        self.nlp = None
        if spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("Warning: spacy English model not found. Run: python -m spacy download en_core_web_sm")
    
    def _load_technical_keywords(self) -> Dict[str, List[str]]:
        """Load technical domain keywords"""
        return {
            'machine_learning': [
                'algorithm', 'neural network', 'deep learning', 'supervised learning',
                'unsupervised learning', 'reinforcement learning', 'gradient descent',
                'backpropagation', 'overfitting', 'regularization', 'cross-validation'
            ],
            'ai': [
                'artificial intelligence', 'natural language processing', 'computer vision',
                'transformer', 'attention mechanism', 'bert', 'gpt', 'llm'
            ],
            'data_science': [
                'data analysis', 'statistics', 'regression', 'classification', 'clustering',
                'feature engineering', 'dimensionality reduction', 'pca'
            ],
            'software_engineering': [
                'programming', 'software development', 'architecture', 'design patterns',
                'api', 'database', 'framework', 'library'
            ],
            'technology': [
                'cloud computing', 'blockchain', 'quantum computing', 'cybersecurity',
                'distributed systems', 'microservices'
            ],
            'science': [
                'research', 'experiment', 'hypothesis', 'methodology', 'peer review',
                'publication', 'analysis', 'validation'
            ]
        }
    
    def analyze_query(self, query: str, context_history: List[str] = None) -> QueryFeatures:
        """
        Perform comprehensive analysis of a query
        
        Args:
            query: The input query to analyze
            context_history: Previous queries/responses for context
            
        Returns:
            QueryFeatures object containing all extracted features
        """
        query = query.strip().lower()
        
        # Basic metrics
        length = len(query.split())
        
        # Complexity assessment
        complexity_score = self._calculate_complexity(query)
        
        # Entity extraction
        entities = self._extract_entities(query)
        
        # Query type classification
        query_type = self._classify_query_type(query)
        
        # Technical domain detection
        technical_domains = self._detect_technical_domains(query)
        
        # Intent analysis
        intent = self._analyze_intent(query)
        
        # Readability score
        readability_score = self._calculate_readability(query)
        
        # Pattern detection
        has_comparatives = self._has_comparative_patterns(query)
        has_conjunctions = self._has_conjunctions(query)
        
        # Overall confidence in analysis
        confidence = self._calculate_confidence(
            query, complexity_score, entities, technical_domains
        )
        
        return QueryFeatures(
            complexity_score=complexity_score,
            entities=entities,
            query_type=query_type,
            technical_domains=technical_domains,
            intent=intent,
            length=length,
            readability_score=readability_score,
            has_comparatives=has_comparatives,
            has_conjunctions=has_conjunctions,
            confidence=confidence
        )
    
    def _calculate_complexity(self, query: str) -> float:
        """Calculate query complexity based on multiple factors"""
        factors = self.config['complexity_features']
        
        # Length factor (normalized)
        length_score = min(len(query.split()) / 20, 1.0)
        
        # Entity count factor
        entities = self._extract_entities(query)
        entity_score = min(len(entities) / 5, 1.0)
        
        # Technical terms factor
        technical_score = self._calculate_technical_density(query)
        
        # Syntactic complexity (based on punctuation, conjunctions, etc.)
        syntactic_score = self._calculate_syntactic_complexity(query)
        
        complexity = (
            factors['length_weight'] * length_score +
            factors['entity_weight'] * entity_score +
            factors['technical_weight'] * technical_score +
            factors['syntactic_weight'] * syntactic_score
        )
        
        return min(complexity, 1.0)
    
    def _extract_entities(self, query: str) -> List[str]:
        """Extract named entities and key terms from query"""
        entities = []
        
        if self.nlp:
            doc = self.nlp(query)
            entities.extend([ent.text for ent in doc.ents])
            # Add noun phrases as potential entities
            entities.extend([chunk.text for chunk in doc.noun_chunks])
        
        # Fallback: simple pattern-based extraction
        if not entities:
            # Extract capitalized words and technical terms
            words = query.split()
            for word in words:
                if word.capitalize() == word or self._is_technical_term(word):
                    entities.append(word)
        
        # Remove duplicates and filter
        entities = list(set([e.strip() for e in entities if len(e) > 2]))
        return entities[:self.config['entity_recognition']['max_entities']]
    
    def _classify_query_type(self, query: str) -> str:
        """Classify the type of query"""
        for query_type, patterns in self.question_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query):
                    return query_type
        return 'general'
    
    def _detect_technical_domains(self, query: str) -> List[str]:
        """Detect technical domains mentioned in the query"""
        domains = []
        for domain, keywords in self.technical_keywords.items():
            for keyword in keywords:
                if keyword in query:
                    domains.append(domain)
                    break
        return list(set(domains))
    
    def _analyze_intent(self, query: str) -> str:
        """Analyze the user's intent"""
        if any(word in query for word in ['learn', 'understand', 'explain']):
            return 'educational'
        elif any(word in query for word in ['solve', 'fix', 'debug', 'troubleshoot']):
            return 'problem_solving'
        elif any(word in query for word in ['compare', 'choose', 'recommend']):
            return 'decision_support'
        elif any(word in query for word in ['create', 'build', 'develop']):
            return 'creative'
        else:
            return 'informational'
    
    def _calculate_readability(self, query: str) -> float:
        """Calculate readability score using multiple metrics"""
        if not textstat:
            return 0.5  # Default neutral score
        
        try:
            fk_score = textstat.flesch_kincaid_grade(query)
            ar_score = textstat.automated_readability_index(query)
            cl_score = textstat.coleman_liau_index(query)
            
            # Normalize scores (higher = more complex)
            normalized_fk = min(fk_score / 20, 1.0)
            normalized_ar = min(ar_score / 20, 1.0)
            normalized_cl = min(cl_score / 20, 1.0)
            
            weights = self.config['readability_metrics']
            return (
                weights['flesch_kincaid_weight'] * normalized_fk +
                weights['automated_readability_weight'] * normalized_ar +
                weights['coleman_liau_weight'] * normalized_cl
            )
        except:
            return 0.5
    
    def _calculate_technical_density(self, query: str) -> float:
        """Calculate density of technical terms in the query"""
        words = query.split()
        technical_count = sum(1 for word in words if self._is_technical_term(word))
        return min(technical_count / max(len(words), 1), 1.0)
    
    def _is_technical_term(self, word: str) -> bool:
        """Check if a word is a technical term"""
        for keywords in self.technical_keywords.values():
            if word in keywords or word in [kw.split()[-1] for kw in keywords]:
                return True
        return False
    
    def _calculate_syntactic_complexity(self, query: str) -> float:
        """Calculate syntactic complexity based on structure"""
        complexity_indicators = [
            len(re.findall(r'[,;:]', query)),  # Punctuation
            len(re.findall(r'\b(and|or|but|however|therefore|because|although)\b', query)),  # Conjunctions
            len(re.findall(r'\(.*?\)', query)),  # Parentheses
            len(re.findall(r'".*?"', query)),   # Quoted text
        ]
        return min(sum(complexity_indicators) / 10, 1.0)
    
    def _has_comparative_patterns(self, query: str) -> bool:
        """Check if query contains comparative language"""
        for pattern in self.comparative_patterns:
            if re.search(pattern, query):
                return True
        return False
    
    def _has_conjunctions(self, query: str) -> bool:
        """Check if query contains conjunctions indicating multiple parts"""
        conjunctions = ['and', 'or', 'but', 'also', 'furthermore', 'additionally', 'moreover']
        return any(conj in query.split() for conj in conjunctions)
    
    def _calculate_confidence(self, query: str, complexity: float, entities: List[str], domains: List[str]) -> float:
        """Calculate confidence in the analysis"""
        confidence_factors = []
        
        # Length factor (very short or very long queries are harder to analyze)
        length = len(query.split())
        if 5 <= length <= 30:
            confidence_factors.append(0.9)
        elif 3 <= length <= 50:
            confidence_factors.append(0.7)
        else:
            confidence_factors.append(0.5)
        
        # Entity extraction confidence
        if entities:
            confidence_factors.append(min(len(entities) / 3, 1.0))
        else:
            confidence_factors.append(0.3)
        
        # Domain detection confidence
        if domains:
            confidence_factors.append(0.8)
        else:
            confidence_factors.append(0.6)
        
        # Complexity score reasonableness
        if 0.2 <= complexity <= 0.8:
            confidence_factors.append(0.9)
        else:
            confidence_factors.append(0.7)
        
        return sum(confidence_factors) / len(confidence_factors)

# Utility functions for testing and debugging
def test_analyzer():
    """Test the query analyzer with sample queries"""
    analyzer = QueryAnalyzer()
    
    test_queries = [
        "What is machine learning?",
        "Compare the performance of transformers versus RNNs in terms of parallel processing and long-range dependencies",
        "How do I implement a neural network from scratch using Python?",
        "Analyze the economic impact of renewable energy adoption in developing countries considering both costs and benefits",
        "Explain quantum entanglement and its applications in quantum computing",
    ]
    
    print("🔍 Testing Query Analyzer")
    print("=" * 60)
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        features = analyzer.analyze_query(query)
        print(f"Complexity: {features.complexity_score:.3f}")
        print(f"Type: {features.query_type}")
        print(f"Entities: {features.entities}")
        print(f"Domains: {features.technical_domains}")
        print(f"Intent: {features.intent}")
        print(f"Confidence: {features.confidence:.3f}")
        print("-" * 40)

if __name__ == "__main__":
    test_analyzer()