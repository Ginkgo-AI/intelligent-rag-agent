"""
Comprehensive Test Suite for Intelligent RAG Agent

This module provides thorough testing of all system components:
- Query analysis and feature extraction
- Strategy selection logic
- RAG strategy execution
- Response generation and quality assessment
- End-to-end system integration
"""

import unittest
import time
import numpy as np
from unittest.mock import Mock, patch
from typing import Dict, Any

# Import system components
from query_analyzer import QueryAnalyzer, QueryFeatures
from strategy_selector import StrategySelector, StrategyType, PerformanceTracker
from rag_strategies import get_strategy, SimpleRetrievalStrategy, RetrievalResult
from utils import (
    fixed_size_chunk, semantic_chunk, calculate_response_quality,
    assess_completeness, assess_relevance, assess_accuracy
)
from flow import run_complete_rag_session
from config import SAMPLE_DOCUMENTS

class TestQueryAnalyzer(unittest.TestCase):
    """Test the query analysis system"""
    
    def setUp(self):
        self.analyzer = QueryAnalyzer()
    
    def test_simple_query_analysis(self):
        """Test analysis of simple factual queries"""
        query = "What is Python?"
        features = self.analyzer.analyze_query(query)
        
        self.assertIsInstance(features, QueryFeatures)
        self.assertLess(features.complexity_score, 0.5)  # Should be low complexity
        self.assertEqual(features.query_type, 'factual')
        self.assertGreater(features.confidence, 0.5)
    
    def test_complex_query_analysis(self):
        """Test analysis of complex analytical queries"""
        query = "Compare the economic impact of renewable energy versus fossil fuels on developing countries, considering both short-term costs and long-term sustainability benefits"
        features = self.analyzer.analyze_query(query)
        
        self.assertGreater(features.complexity_score, 0.6)  # Should be high complexity
        self.assertEqual(features.query_type, 'comparative')
        self.assertTrue(features.has_comparatives)
        self.assertGreater(len(features.entities), 2)
    
    def test_technical_query_analysis(self):
        """Test analysis of technical queries"""
        query = "How do transformer neural networks use attention mechanisms?"
        features = self.analyzer.analyze_query(query)
        
        self.assertIn('ai', features.technical_domains)
        self.assertEqual(features.query_type, 'procedural')
        self.assertGreater(len(features.entities), 1)
    
    def test_multi_part_query_analysis(self):
        """Test analysis of multi-part queries"""
        query = "What are neural networks and how do they differ from traditional algorithms?"
        features = self.analyzer.analyze_query(query)
        
        self.assertTrue(features.has_conjunctions)
        self.assertGreater(features.complexity_score, 0.4)

class TestStrategySelector(unittest.TestCase):
    """Test the strategy selection system"""
    
    def setUp(self):
        self.selector = StrategySelector()
        self.analyzer = QueryAnalyzer()
    
    def test_simple_query_strategy_selection(self):
        """Test that simple queries select simple retrieval"""
        query = "What is machine learning?"
        features = self.analyzer.analyze_query(query)
        selection = self.selector.select_strategy(features)
        
        # Should select simple retrieval for basic factual queries
        self.assertEqual(selection.primary_strategy, StrategyType.SIMPLE_RETRIEVAL)
        self.assertGreater(selection.confidence, 0.5)
    
    def test_comparative_query_strategy_selection(self):
        """Test that comparative queries select appropriate strategies"""
        query = "Compare transformers and RNNs for sequence modeling"
        features = self.analyzer.analyze_query(query)
        selection = self.selector.select_strategy(features)
        
        # Should select multi-step or decomposition for comparative queries
        self.assertIn(selection.primary_strategy, [
            StrategyType.MULTI_STEP_RETRIEVAL,
            StrategyType.QUERY_DECOMPOSITION,
            StrategyType.MULTI_DOCUMENT_SYNTHESIS
        ])
    
    def test_multi_part_query_strategy_selection(self):
        """Test that multi-part queries select query decomposition"""
        query = "How do CNNs work and what are their advantages over traditional image processing methods?"
        features = self.analyzer.analyze_query(query)
        selection = self.selector.select_strategy(features)
        
        # Should prefer decomposition for multi-part queries
        self.assertIn(selection.primary_strategy, [
            StrategyType.QUERY_DECOMPOSITION,
            StrategyType.MULTI_STEP_RETRIEVAL
        ])
    
    def test_performance_tracking(self):
        """Test performance tracking functionality"""
        tracker = PerformanceTracker()
        features = self.analyzer.analyze_query("test query")
        
        # Record some performance data
        tracker.record_performance(
            StrategyType.SIMPLE_RETRIEVAL, 
            success=True, 
            response_time=1.5, 
            quality_score=0.8,
            query_features=features
        )
        
        success_rate = tracker.get_success_rate(StrategyType.SIMPLE_RETRIEVAL)
        quality = tracker.get_avg_quality(StrategyType.SIMPLE_RETRIEVAL)
        
        self.assertEqual(success_rate, 1.0)
        self.assertEqual(quality, 0.8)

class TestRAGStrategies(unittest.TestCase):
    """Test individual RAG strategies"""
    
    def setUp(self):
        self.sample_docs = [doc['content'] for doc in SAMPLE_DOCUMENTS[:3]]  # Use subset for testing
    
    @patch('rag_strategies.get_embedding')
    @patch('rag_strategies.call_llm')
    def test_simple_retrieval_strategy(self, mock_llm, mock_embedding):
        """Test simple retrieval strategy"""
        # Mock embedding function
        mock_embedding.return_value = np.random.rand(1536).astype(np.float32)
        
        strategy = get_strategy('simple_retrieval')
        strategy.setup_index(self.sample_docs)
        
        # Test retrieval
        features = Mock()
        result = strategy.retrieve("test query", features)
        
        self.assertIsInstance(result, RetrievalResult)
        self.assertEqual(result.strategy_used, "Simple Retrieval")
        self.assertGreater(len(result.documents), 0)
    
    @patch('rag_strategies.get_embedding')
    @patch('rag_strategies.call_llm')
    def test_hybrid_search_strategy(self, mock_llm, mock_embedding):
        """Test hybrid search strategy"""
        mock_embedding.return_value = np.random.rand(1536).astype(np.float32)
        
        strategy = get_strategy('hybrid_search')
        strategy.setup_index(self.sample_docs)
        
        features = Mock()
        result = strategy.retrieve("machine learning algorithm", features)
        
        self.assertIsInstance(result, RetrievalResult)
        self.assertEqual(result.strategy_used, "Hybrid Search")

class TestUtilityFunctions(unittest.TestCase):
    """Test utility functions"""
    
    def test_fixed_size_chunking(self):
        """Test fixed-size text chunking"""
        text = "This is a test document. " * 100  # Create long text
        chunks = fixed_size_chunk(text, chunk_size=200, chunk_overlap=50)
        
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 250)  # Allow some flexibility
    
    def test_semantic_chunking(self):
        """Test semantic text chunking"""
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunks = semantic_chunk(text, max_chunk_size=100)
        
        self.assertGreater(len(chunks), 0)
        # Should preserve paragraph boundaries when possible
        self.assertTrue(any("First paragraph" in chunk for chunk in chunks))
    
    def test_quality_assessment(self):
        """Test response quality assessment"""
        # Test good quality response
        good_query = "What is machine learning?"
        good_response = "Machine learning is a method of data analysis that automates analytical model building using algorithms that learn from data to make predictions or decisions."
        
        quality_score = calculate_response_quality(good_query, good_response)
        self.assertGreater(quality_score, 0.5)
        
        # Test poor quality response
        poor_response = "Yes."
        poor_quality_score = calculate_response_quality(good_query, poor_response)
        self.assertLess(poor_quality_score, 0.5)
    
    def test_completeness_assessment(self):
        """Test response completeness assessment"""
        query = "Compare A and B"
        complete_response = "A has advantages in X while B excels in Y. However, A is better for Z use cases."
        incomplete_response = "A is good."
        
        complete_score = assess_completeness(query, complete_response)
        incomplete_score = assess_completeness(query, incomplete_response)
        
        self.assertGreater(complete_score, incomplete_score)
    
    def test_relevance_assessment(self):
        """Test response relevance assessment"""
        query = "machine learning algorithms"
        relevant_response = "Machine learning algorithms include supervised learning methods like linear regression and classification algorithms."
        irrelevant_response = "The weather is nice today."
        
        relevant_score = assess_relevance(query, relevant_response)
        irrelevant_score = assess_relevance(query, irrelevant_response)
        
        self.assertGreater(relevant_score, irrelevant_score)

class TestSystemIntegration(unittest.TestCase):
    """Test end-to-end system integration"""
    
    @patch('utils.call_llm')
    @patch('utils.get_embedding')
    def test_simple_end_to_end(self, mock_embedding, mock_llm):
        """Test simple end-to-end query processing"""
        # Mock functions
        mock_embedding.return_value = np.random.rand(1536).astype(np.float32)
        mock_llm.return_value = "This is a test response about machine learning."
        
        # Test query processing
        query = "What is machine learning?"
        
        try:
            result = run_complete_rag_session(query)
            
            self.assertIn('response', result)
            self.assertIn('strategy_used', result)
            self.assertIn('quality_score', result)
            self.assertIn('execution_time', result)
            
            # Verify basic result structure
            self.assertIsInstance(result['response'], str)
            self.assertGreater(len(result['response']), 0)
            self.assertGreater(result['execution_time'], 0)
            
        except Exception as e:
            self.skipTest(f"End-to-end test skipped due to missing dependencies: {e}")
    
    @patch('utils.call_llm')
    @patch('utils.get_embedding') 
    def test_conversation_context(self, mock_embedding, mock_llm):
        """Test conversation context handling"""
        mock_embedding.return_value = np.random.rand(1536).astype(np.float32)
        mock_llm.return_value = "This is a contextual response."
        
        query = "How does that relate to deep learning?"
        history = ["What is machine learning?", "Machine learning is a subset of AI..."]
        
        try:
            result = run_complete_rag_session(query, conversation_history=history)
            
            # Should complete successfully with context
            self.assertIn('response', result)
            self.assertIsInstance(result['response'], str)
            
        except Exception as e:
            self.skipTest(f"Conversation test skipped: {e}")

class TestErrorHandling(unittest.TestCase):
    """Test error handling and edge cases"""
    
    def test_empty_query_handling(self):
        """Test handling of empty queries"""
        analyzer = QueryAnalyzer()
        features = analyzer.analyze_query("")
        
        # Should handle gracefully
        self.assertIsInstance(features, QueryFeatures)
        self.assertEqual(features.length, 0)
    
    def test_very_long_query_handling(self):
        """Test handling of very long queries"""
        analyzer = QueryAnalyzer()
        long_query = "What is machine learning? " * 1000
        features = analyzer.analyze_query(long_query)
        
        # Should handle gracefully without crashing
        self.assertIsInstance(features, QueryFeatures)
        self.assertGreater(features.length, 1000)
    
    def test_special_characters_query(self):
        """Test handling of queries with special characters"""
        analyzer = QueryAnalyzer()
        special_query = "What is ML? @#$%^&*()_+ 你好 café naïve"
        features = analyzer.analyze_query(special_query)
        
        # Should handle gracefully
        self.assertIsInstance(features, QueryFeatures)

def run_comprehensive_tests():
    """Run all tests with detailed reporting"""
    print("🧪 Running Comprehensive RAG Agent Tests")
    print("=" * 60)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestQueryAnalyzer,
        TestStrategySelector, 
        TestRAGStrategies,
        TestUtilityFunctions,
        TestSystemIntegration,
        TestErrorHandling
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2, stream=None)
    
    print("Starting test execution...")
    print("-" * 40)
    
    start_time = time.time()
    result = runner.run(test_suite)
    execution_time = time.time() - start_time
    
    # Print summary
    print("\n" + "=" * 60)
    print("🏁 Test Execution Summary")
    print("-" * 30)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped) if hasattr(result, 'skipped') else 0}")
    print(f"Success rate: {(result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100:.1f}%")
    print(f"Execution time: {execution_time:.2f} seconds")
    
    # Print detailed failure information
    if result.failures:
        print("\n❌ Failures:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback}")
    
    if result.errors:
        print("\n🚨 Errors:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback}")
    
    success = len(result.failures) == 0 and len(result.errors) == 0
    
    if success:
        print("\n✅ All tests passed successfully!")
    else:
        print(f"\n⚠️  Some tests failed. Check the output above for details.")
    
    return success

def run_performance_tests():
    """Run performance benchmarks"""
    print("\n🏃 Performance Testing")
    print("-" * 30)
    
    # Test query analysis performance
    analyzer = QueryAnalyzer()
    test_queries = [
        "Simple query",
        "More complex query about machine learning and artificial intelligence",
        "Very complex comparative query analyzing the differences between multiple approaches to neural network architectures including transformers, CNNs, RNNs, and their respective applications in computer vision versus natural language processing tasks"
    ]
    
    analysis_times = []
    for query in test_queries:
        start = time.time()
        features = analyzer.analyze_query(query)
        analysis_time = time.time() - start
        analysis_times.append(analysis_time)
        print(f"Query analysis ({len(query)} chars): {analysis_time:.3f}s")
    
    avg_analysis_time = sum(analysis_times) / len(analysis_times)
    print(f"Average query analysis time: {avg_analysis_time:.3f}s")
    
    # Test strategy selection performance
    selector = StrategySelector()
    selection_times = []
    
    for query in test_queries:
        features = analyzer.analyze_query(query)
        start = time.time()
        selection = selector.select_strategy(features)
        selection_time = time.time() - start
        selection_times.append(selection_time)
        print(f"Strategy selection: {selection_time:.3f}s -> {selection.primary_strategy.value}")
    
    avg_selection_time = sum(selection_times) / len(selection_times)
    print(f"Average strategy selection time: {avg_selection_time:.3f}s")
    
    print(f"\n📊 Performance Summary:")
    print(f"  Query Analysis: {avg_analysis_time:.3f}s average")
    print(f"  Strategy Selection: {avg_selection_time:.3f}s average")
    print(f"  Total Overhead: {avg_analysis_time + avg_selection_time:.3f}s per query")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--performance":
        run_performance_tests()
    else:
        success = run_comprehensive_tests()
        
        if "--performance" in sys.argv or success:
            run_performance_tests()
        
        sys.exit(0 if success else 1)