"""
Strategy Selection Module for Intelligent RAG Agent

This module implements intelligent strategy selection logic that analyzes
query characteristics and selects the optimal RAG strategy based on:
- Query complexity and structure
- Entity types and technical domains
- Intent and context
- Performance history and confidence scores
"""

import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import json
import time
from config import STRATEGY_CONFIG, QUALITY_CONFIG
from query_analyzer import QueryFeatures

class StrategyType(Enum):
    """Enumeration of available RAG strategies"""
    SIMPLE_RETRIEVAL = "simple_retrieval"
    HYBRID_SEARCH = "hybrid_search"
    MULTI_STEP_RETRIEVAL = "multi_step_retrieval"
    QUERY_DECOMPOSITION = "query_decomposition"
    CONTEXTUAL_REFINEMENT = "contextual_refinement"
    MULTI_DOCUMENT_SYNTHESIS = "multi_document_synthesis"

@dataclass
class StrategySelection:
    """Result of strategy selection process"""
    primary_strategy: StrategyType
    fallback_strategies: List[StrategyType]
    confidence: float
    reasoning: str
    selection_metadata: Dict[str, Any]

class PerformanceTracker:
    """Tracks performance metrics for strategy selection optimization"""
    
    def __init__(self):
        self.performance_history = {}
        self.strategy_success_rates = {}
        self.avg_response_times = {}
        self.quality_scores = {}
    
    def record_performance(self, strategy: StrategyType, success: bool, 
                          response_time: float, quality_score: float,
                          query_features: QueryFeatures):
        """Record performance metrics for a strategy"""
        strategy_name = strategy.value
        
        if strategy_name not in self.performance_history:
            self.performance_history[strategy_name] = []
            self.strategy_success_rates[strategy_name] = []
            self.avg_response_times[strategy_name] = []
            self.quality_scores[strategy_name] = []
        
        # Record metrics
        self.performance_history[strategy_name].append({
            'timestamp': time.time(),
            'success': success,
            'response_time': response_time,
            'quality_score': quality_score,
            'query_complexity': query_features.complexity_score,
            'query_type': query_features.query_type,
            'entities_count': len(query_features.entities)
        })
        
        self.strategy_success_rates[strategy_name].append(success)
        self.avg_response_times[strategy_name].append(response_time)
        self.quality_scores[strategy_name].append(quality_score)
        
        # Keep only recent history (last 100 records)
        if len(self.performance_history[strategy_name]) > 100:
            self.performance_history[strategy_name] = self.performance_history[strategy_name][-100:]
            self.strategy_success_rates[strategy_name] = self.strategy_success_rates[strategy_name][-100:]
            self.avg_response_times[strategy_name] = self.avg_response_times[strategy_name][-100:]
            self.quality_scores[strategy_name] = self.quality_scores[strategy_name][-100:]
    
    def get_success_rate(self, strategy: StrategyType) -> float:
        """Get success rate for a strategy"""
        strategy_name = strategy.value
        if strategy_name not in self.strategy_success_rates or not self.strategy_success_rates[strategy_name]:
            return 0.5  # Default neutral success rate
        
        recent_results = self.strategy_success_rates[strategy_name][-20:]  # Last 20 attempts
        return sum(recent_results) / len(recent_results)
    
    def get_avg_quality(self, strategy: StrategyType) -> float:
        """Get average quality score for a strategy"""
        strategy_name = strategy.value
        if strategy_name not in self.quality_scores or not self.quality_scores[strategy_name]:
            return 0.5  # Default neutral quality
        
        recent_scores = self.quality_scores[strategy_name][-20:]
        return sum(recent_scores) / len(recent_scores)
    
    def get_performance_score(self, strategy: StrategyType) -> float:
        """Get combined performance score for a strategy"""
        success_rate = self.get_success_rate(strategy)
        avg_quality = self.get_avg_quality(strategy)
        return (success_rate + avg_quality) / 2

class StrategySelector:
    """
    Intelligent strategy selector that chooses optimal RAG strategies
    based on query characteristics and performance history
    """
    
    def __init__(self):
        self.performance_tracker = PerformanceTracker()
        self.selection_rules = self._initialize_selection_rules()
        self.strategy_weights = self._initialize_strategy_weights()
    
    def _initialize_selection_rules(self) -> Dict[str, Any]:
        """Initialize strategy selection rules based on query characteristics"""
        return {
            'simple_retrieval': {
                'conditions': [
                    lambda qf: qf.complexity_score <= STRATEGY_CONFIG['simple_retrieval']['complexity_threshold'],
                    lambda qf: len(qf.entities) <= STRATEGY_CONFIG['simple_retrieval']['entity_count_max'],
                    lambda qf: qf.length <= STRATEGY_CONFIG['simple_retrieval']['query_length_max'],
                    lambda qf: qf.query_type in ['factual', 'general']
                ],
                'weight_bonus': 0.2,
                'description': "Low complexity, factual queries with few entities"
            },
            
            'hybrid_search': {
                'conditions': [
                    lambda qf: qf.complexity_score <= STRATEGY_CONFIG['hybrid_search']['complexity_threshold'],
                    lambda qf: STRATEGY_CONFIG['hybrid_search']['entity_count_range'][0] <= len(qf.entities) <= STRATEGY_CONFIG['hybrid_search']['entity_count_range'][1],
                    lambda qf: len(qf.technical_domains) >= STRATEGY_CONFIG['hybrid_search']['technical_terms_min'],
                    lambda qf: qf.query_type in ['factual', 'procedural', 'general']
                ],
                'weight_bonus': 0.15,
                'description': "Technical queries with moderate complexity and specific entities"
            },
            
            'multi_step_retrieval': {
                'conditions': [
                    lambda qf: qf.complexity_score >= STRATEGY_CONFIG['multi_step_retrieval']['complexity_threshold'],
                    lambda qf: len(qf.entities) >= STRATEGY_CONFIG['multi_step_retrieval']['entity_count_min'],
                    lambda qf: qf.has_comparatives,
                    lambda qf: qf.query_type in ['comparative', 'analytical']
                ],
                'weight_bonus': 0.25,
                'description': "Complex comparative or analytical queries requiring multiple information sources"
            },
            
            'query_decomposition': {
                'conditions': [
                    lambda qf: qf.complexity_score >= STRATEGY_CONFIG['query_decomposition']['complexity_threshold'],
                    lambda qf: qf.has_conjunctions,
                    lambda qf: qf.length > 15,  # Longer queries often have multiple parts
                    lambda qf: qf.query_type in ['analytical', 'procedural']
                ],
                'weight_bonus': 0.3,
                'description': "Multi-part queries that can be broken into simpler components"
            },
            
            'contextual_refinement': {
                'conditions': [
                    lambda qf: qf.complexity_score >= 0.4,
                    lambda qf: qf.intent in ['educational', 'problem_solving'],
                    lambda qf: len(qf.technical_domains) > 0,
                    lambda qf: qf.confidence < 0.8  # Lower confidence suggests need for refinement
                ],
                'weight_bonus': 0.1,
                'description': "Queries that may benefit from iterative refinement and context building"
            },
            
            'multi_document_synthesis': {
                'conditions': [
                    lambda qf: qf.complexity_score >= STRATEGY_CONFIG['multi_document_synthesis']['complexity_threshold'],
                    lambda qf: qf.intent in ['educational', 'decision_support'],
                    lambda qf: len(qf.entities) >= 3,
                    lambda qf: qf.query_type in ['analytical', 'comparative']
                ],
                'weight_bonus': 0.35,
                'description': "Complex queries requiring comprehensive analysis from multiple sources"
            }
        }
    
    def _initialize_strategy_weights(self) -> Dict[StrategyType, float]:
        """Initialize base weights for strategies"""
        return {
            StrategyType.SIMPLE_RETRIEVAL: 1.0,
            StrategyType.HYBRID_SEARCH: 0.9,
            StrategyType.MULTI_STEP_RETRIEVAL: 0.8,
            StrategyType.QUERY_DECOMPOSITION: 0.7,
            StrategyType.CONTEXTUAL_REFINEMENT: 0.6,
            StrategyType.MULTI_DOCUMENT_SYNTHESIS: 0.5
        }
    
    def select_strategy(self, query_features: QueryFeatures, 
                       context: Optional[Dict] = None) -> StrategySelection:
        """
        Select the optimal RAG strategy based on query features and context
        
        Args:
            query_features: Analyzed features of the query
            context: Optional context including conversation history
            
        Returns:
            StrategySelection with primary strategy and fallbacks
        """
        print(f"🎯 Analyzing strategy options for query features...")
        
        # Calculate scores for each strategy
        strategy_scores = self._calculate_strategy_scores(query_features, context)
        
        # Sort strategies by score
        sorted_strategies = sorted(strategy_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Select primary strategy
        primary_strategy = sorted_strategies[0][0]
        primary_score = sorted_strategies[0][1]
        
        # Select fallback strategies (top 2-3 alternatives)
        fallback_strategies = [strategy for strategy, _ in sorted_strategies[1:4]]
        
        # Calculate overall confidence
        confidence = min(primary_score, 1.0)
        
        # Generate reasoning
        reasoning = self._generate_reasoning(primary_strategy, query_features, strategy_scores)
        
        # Create selection metadata
        metadata = {
            'all_scores': {strategy.value: score for strategy, score in strategy_scores.items()},
            'selection_factors': self._get_selection_factors(primary_strategy, query_features),
            'performance_influence': self._get_performance_influence(primary_strategy)
        }
        
        print(f"   Selected: {primary_strategy.value} (confidence: {confidence:.3f})")
        print(f"   Reasoning: {reasoning[:100]}...")
        
        return StrategySelection(
            primary_strategy=primary_strategy,
            fallback_strategies=fallback_strategies,
            confidence=confidence,
            reasoning=reasoning,
            selection_metadata=metadata
        )
    
    def _calculate_strategy_scores(self, query_features: QueryFeatures, 
                                 context: Optional[Dict] = None) -> Dict[StrategyType, float]:
        """Calculate scores for each strategy based on query features"""
        scores = {}
        
        for strategy in StrategyType:
            # Start with base weight
            score = self.strategy_weights[strategy]
            
            # Apply rule-based scoring
            rule_score = self._apply_selection_rules(strategy, query_features)
            score += rule_score
            
            # Apply performance-based adjustment
            performance_score = self.performance_tracker.get_performance_score(strategy)
            score *= (0.7 + 0.3 * performance_score)  # 30% influence from performance
            
            # Apply context-based adjustments
            if context:
                context_score = self._apply_context_adjustments(strategy, query_features, context)
                score += context_score
            
            # Ensure score is positive
            scores[strategy] = max(score, 0.1)
        
        return scores
    
    def _apply_selection_rules(self, strategy: StrategyType, 
                             query_features: QueryFeatures) -> float:
        """Apply rule-based scoring for a strategy"""
        strategy_name = strategy.value
        
        if strategy_name not in self.selection_rules:
            return 0.0
        
        rules = self.selection_rules[strategy_name]
        conditions = rules['conditions']
        
        # Check how many conditions are satisfied
        satisfied_conditions = sum(1 for condition in conditions if condition(query_features))
        condition_score = satisfied_conditions / len(conditions)
        
        # Apply weight bonus if most conditions are satisfied
        if condition_score >= 0.6:
            return rules['weight_bonus'] * condition_score
        else:
            return -0.1 * (1 - condition_score)  # Small penalty if conditions not met
    
    def _apply_context_adjustments(self, strategy: StrategyType, 
                                 query_features: QueryFeatures,
                                 context: Dict) -> float:
        """Apply context-based scoring adjustments"""
        adjustment = 0.0
        
        # Conversation history context
        if 'history' in context and context['history']:
            if strategy == StrategyType.CONTEXTUAL_REFINEMENT:
                adjustment += 0.2  # Bonus for contextual strategy with history
            elif strategy == StrategyType.SIMPLE_RETRIEVAL:
                adjustment -= 0.1  # Penalty for simple strategy with rich context
        
        # Previous strategy performance in this session
        if 'previous_strategies' in context:
            prev_strategies = context['previous_strategies']
            if strategy.value in prev_strategies:
                # Slight penalty for recently used strategies (encourage diversity)
                adjustment -= 0.05
        
        # Time constraints
        if 'time_constraint' in context and context['time_constraint'] == 'fast':
            if strategy in [StrategyType.SIMPLE_RETRIEVAL, StrategyType.HYBRID_SEARCH]:
                adjustment += 0.15  # Bonus for faster strategies
            else:
                adjustment -= 0.1   # Penalty for slower strategies
        
        return adjustment
    
    def _generate_reasoning(self, strategy: StrategyType, 
                          query_features: QueryFeatures,
                          strategy_scores: Dict[StrategyType, float]) -> str:
        """Generate human-readable reasoning for strategy selection"""
        strategy_name = strategy.value
        
        # Get strategy description
        description = self.selection_rules.get(strategy_name, {}).get('description', 'Strategy selected based on scoring')
        
        # Key factors that influenced selection
        factors = []
        
        if query_features.complexity_score > 0.7:
            factors.append(f"high complexity ({query_features.complexity_score:.2f})")
        elif query_features.complexity_score < 0.3:
            factors.append(f"low complexity ({query_features.complexity_score:.2f})")
        
        if len(query_features.entities) > 3:
            factors.append(f"many entities ({len(query_features.entities)})")
        elif len(query_features.entities) == 1:
            factors.append("single entity")
        
        if query_features.has_comparatives:
            factors.append("comparative analysis needed")
        
        if query_features.has_conjunctions:
            factors.append("multi-part question")
        
        if query_features.technical_domains:
            factors.append(f"technical domains: {', '.join(query_features.technical_domains[:2])}")
        
        if query_features.intent:
            factors.append(f"intent: {query_features.intent}")
        
        # Performance influence
        performance = self.performance_tracker.get_performance_score(strategy)
        if performance > 0.7:
            factors.append("strong historical performance")
        elif performance < 0.4:
            factors.append("opportunity for strategy validation")
        
        factor_text = "; ".join(factors) if factors else "general suitability"
        
        return f"{description}. Key factors: {factor_text}."
    
    def _get_selection_factors(self, strategy: StrategyType, 
                             query_features: QueryFeatures) -> Dict[str, Any]:
        """Get detailed factors that influenced strategy selection"""
        return {
            'complexity_score': query_features.complexity_score,
            'entity_count': len(query_features.entities),
            'technical_domains': query_features.technical_domains,
            'query_type': query_features.query_type,
            'intent': query_features.intent,
            'has_comparatives': query_features.has_comparatives,
            'has_conjunctions': query_features.has_conjunctions,
            'confidence': query_features.confidence
        }
    
    def _get_performance_influence(self, strategy: StrategyType) -> Dict[str, float]:
        """Get performance metrics that influenced selection"""
        return {
            'success_rate': self.performance_tracker.get_success_rate(strategy),
            'avg_quality': self.performance_tracker.get_avg_quality(strategy),
            'overall_performance': self.performance_tracker.get_performance_score(strategy)
        }
    
    def record_strategy_performance(self, strategy: StrategyType, success: bool,
                                  response_time: float, quality_score: float,
                                  query_features: QueryFeatures):
        """Record performance of a strategy execution"""
        self.performance_tracker.record_performance(
            strategy, success, response_time, quality_score, query_features
        )
    
    def get_fallback_strategy(self, failed_strategy: StrategyType, 
                            query_features: QueryFeatures) -> StrategyType:
        """Get fallback strategy when primary strategy fails"""
        fallback_order = QUALITY_CONFIG['fallback_strategies']['escalation_strategies']
        
        # Remove the failed strategy from consideration
        available_strategies = [s for s in fallback_order if s != failed_strategy.value]
        
        if available_strategies:
            return StrategyType(available_strategies[0])
        else:
            # Default fallback to simple retrieval if all else fails
            return StrategyType.SIMPLE_RETRIEVAL
    
    def save_performance_data(self, filepath: str):
        """Save performance tracking data to file"""
        data = {
            'performance_history': self.performance_tracker.performance_history,
            'strategy_success_rates': {k: v for k, v in self.performance_tracker.strategy_success_rates.items()},
            'avg_response_times': {k: v for k, v in self.performance_tracker.avg_response_times.items()},
            'quality_scores': {k: v for k, v in self.performance_tracker.quality_scores.items()}
        }
        
        try:
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"💾 Performance data saved to {filepath}")
        except Exception as e:
            print(f"❌ Failed to save performance data: {e}")
    
    def load_performance_data(self, filepath: str):
        """Load performance tracking data from file"""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            self.performance_tracker.performance_history = data.get('performance_history', {})
            self.performance_tracker.strategy_success_rates = data.get('strategy_success_rates', {})
            self.performance_tracker.avg_response_times = data.get('avg_response_times', {})
            self.performance_tracker.quality_scores = data.get('quality_scores', {})
            
            print(f"💾 Performance data loaded from {filepath}")
        except FileNotFoundError:
            print(f"📝 No existing performance data found at {filepath}")
        except Exception as e:
            print(f"❌ Failed to load performance data: {e}")


# Testing and utility functions
def test_strategy_selector():
    """Test the strategy selector with sample queries"""
    from query_analyzer import QueryAnalyzer
    
    analyzer = QueryAnalyzer()
    selector = StrategySelector()
    
    test_queries = [
        "What is Python?",  # Should select simple_retrieval
        "Compare machine learning algorithms for image classification",  # Should select multi_step_retrieval
        "How do transformers work and what makes them better than RNNs for NLP tasks?",  # Should select query_decomposition
        "Analyze the economic and environmental impacts of renewable energy adoption",  # Should select multi_document_synthesis
        "Explain quantum computing concepts in simple terms",  # Should select hybrid_search
    ]
    
    print("🎯 Testing Strategy Selector")
    print("=" * 70)
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 50)
        
        # Analyze query
        features = analyzer.analyze_query(query)
        
        # Select strategy
        selection = selector.select_strategy(features)
        
        print(f"Primary Strategy: {selection.primary_strategy.value}")
        print(f"Confidence: {selection.confidence:.3f}")
        print(f"Reasoning: {selection.reasoning}")
        print(f"Fallbacks: {[s.value for s in selection.fallback_strategies[:2]]}")
        
        # Show top scores
        scores = selection.selection_metadata['all_scores']
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
        print("Top 3 scores:")
        for strategy, score in sorted_scores:
            print(f"  {strategy}: {score:.3f}")

if __name__ == "__main__":
    test_strategy_selector()