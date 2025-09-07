# Developer Guide - Intelligent RAG Agent

This guide provides comprehensive instructions for developers to integrate, customize, and extend the Intelligent RAG Agent system.

## Quick Start

### Installation

```bash
# Clone the repository (if applicable)
cd cookbook/pocketflow-rag-agent

# Install dependencies
pip install -r requirements.txt

# Set OpenAI API key
export OPENAI_API_KEY="your-openai-api-key"

# Run interactive demo
python main.py
```

### Basic Usage

```python
from flow import run_complete_rag_session

# Process a single query
result = run_complete_rag_session("What is machine learning?")
print(f"Response: {result['response']}")
print(f"Strategy used: {result['strategy_used']}")
```

## Core APIs

### 1. Query Processing API

#### Basic Query Processing
```python
from flow import run_complete_rag_session

# Simple query
result = run_complete_rag_session(
    query="What are neural networks?",
    documents=None,  # Uses default sample documents
    conversation_history=None
)

# With custom documents
custom_docs = ["Document 1 content...", "Document 2 content..."]
result = run_complete_rag_session(
    query="Query about custom docs",
    documents=custom_docs
)

# With conversation context
history = ["Previous question", "Previous response"]
result = run_complete_rag_session(
    query="Follow-up question",
    conversation_history=history
)
```

#### Batch Processing
```python
from flow import run_batch_queries

queries = [
    "What is AI?",
    "How does machine learning work?",
    "Compare supervised and unsupervised learning"
]

results = run_batch_queries(queries, documents=custom_docs)
for result in results:
    print(f"Query: {result['query']}")
    print(f"Strategy: {result['strategy_used']}")
    print(f"Quality: {result['quality_score']}")
```

### 2. Component-Level APIs

#### Query Analysis
```python
from query_analyzer import QueryAnalyzer

analyzer = QueryAnalyzer()
features = analyzer.analyze_query("Compare transformers and RNNs")

print(f"Complexity: {features.complexity_score}")
print(f"Query type: {features.query_type}")
print(f"Entities: {features.entities}")
print(f"Technical domains: {features.technical_domains}")
```

#### Strategy Selection
```python
from strategy_selector import StrategySelector
from query_analyzer import QueryAnalyzer

analyzer = QueryAnalyzer()
selector = StrategySelector()

query_features = analyzer.analyze_query("Complex analytical query")
selection = selector.select_strategy(query_features)

print(f"Primary strategy: {selection.primary_strategy.value}")
print(f"Confidence: {selection.confidence}")
print(f"Reasoning: {selection.reasoning}")
```

#### Direct Strategy Usage
```python
from rag_strategies import get_strategy
from utils import setup_document_index

# Setup documents and index
documents = ["Doc 1", "Doc 2", "Doc 3"]
index_data = setup_document_index(documents)

# Use specific strategy
strategy = get_strategy('hybrid_search')
strategy.setup_index(documents, index_data['embeddings'])

# Retrieve documents
query_features = analyzer.analyze_query("test query")
result = strategy.retrieve("test query", query_features)

print(f"Retrieved {len(result.documents)} documents")
print(f"Confidence: {result.confidence}")
```

## Customization Guide

### 1. Adding Custom RAG Strategies

Create a new strategy by inheriting from `BaseRAGStrategy`:

```python
# custom_strategy.py
from rag_strategies import BaseRAGStrategy, RetrievalResult
import numpy as np

class CustomRetrievalStrategy(BaseRAGStrategy):
    def __init__(self):
        super().__init__("Custom Strategy", {
            "param1": "value1",
            "param2": "value2"
        })
    
    def retrieve(self, query, query_features, context=None):
        # Implement your custom retrieval logic
        
        # Example: Custom scoring mechanism
        query_embedding = get_embedding(query)
        
        # Your custom retrieval algorithm here
        documents = self.custom_retrieval_logic(query_embedding)
        scores = self.custom_scoring_logic(documents, query)
        
        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={"custom_param": "value"},
            strategy_used=self.name,
            confidence=max(scores) if scores else 0.0
        )
    
    def custom_retrieval_logic(self, query_embedding):
        # Your implementation
        pass
    
    def custom_scoring_logic(self, documents, query):
        # Your implementation
        pass
```

Register your strategy:

```python
# In rag_strategies.py
from custom_strategy import CustomRetrievalStrategy

STRATEGY_REGISTRY['custom_strategy'] = CustomRetrievalStrategy
```

### 2. Configuring Strategy Selection Rules

Modify strategy selection in `strategy_selector.py`:

```python
# Add selection rules for your custom strategy
self.selection_rules['custom_strategy'] = {
    'conditions': [
        lambda qf: qf.complexity_score > 0.8,  # Very complex queries
        lambda qf: 'specific_domain' in qf.technical_domains,
        lambda qf: qf.intent == 'creative'
    ],
    'weight_bonus': 0.4,
    'description': "Custom strategy for specific use cases"
}
```

### 3. Custom Document Processing

#### Custom Chunking Strategy
```python
from utils import semantic_chunk

def custom_chunking_strategy(text, max_chunk_size=1000):
    # Implement domain-specific chunking
    # Example: Scientific paper chunking by sections
    sections = extract_sections(text)  # Your implementation
    chunks = []
    
    for section in sections:
        if len(section) > max_chunk_size:
            chunks.extend(semantic_chunk(section, max_chunk_size))
        else:
            chunks.append(section)
    
    return chunks

# Use in document indexing
from utils import setup_document_index

# Monkey patch or extend setup_document_index to use custom chunking
```

#### Custom Embedding Models
```python
# In utils.py or custom module
from sentence_transformers import SentenceTransformer

class CustomEmbeddingProvider:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def get_embedding(self, text):
        return self.model.encode(text)
    
    def get_embeddings_batch(self, texts):
        return self.model.encode(texts)

# Use in configuration
custom_embedder = CustomEmbeddingProvider()
```

### 4. Custom Quality Assessment

```python
from utils import calculate_response_quality

def custom_quality_assessment(query, response, retrieval_result, query_features):
    # Your custom quality metrics
    domain_relevance = assess_domain_relevance(query, response)
    technical_accuracy = assess_technical_accuracy(response)
    completeness = assess_completeness_custom(query, response)
    
    # Weighted combination
    quality_score = (
        domain_relevance * 0.4 +
        technical_accuracy * 0.3 +
        completeness * 0.3
    )
    
    return quality_score

# Integrate into quality assessment node
# Modify QualityAssessmentNode.exec() to use custom assessment
```

## Advanced Integration Patterns

### 1. Multi-Agent Collaboration

```python
from flow import create_rag_agent_flow
import asyncio

class MultiAgentRAGSystem:
    def __init__(self):
        self.specialist_agents = {
            'technical': create_rag_agent_flow(),
            'general': create_rag_agent_flow(),
            'creative': create_rag_agent_flow()
        }
    
    async def process_query(self, query):
        # Route to appropriate specialist
        agent_type = self.determine_agent_type(query)
        agent = self.specialist_agents[agent_type]
        
        # Process with selected agent
        result = agent.run({"query": query})
        return result
    
    def determine_agent_type(self, query):
        # Your routing logic
        pass
```

### 2. Real-time Learning Integration

```python
class AdaptiveRAGAgent:
    def __init__(self):
        self.agent_flow = create_rag_agent_flow()
        self.feedback_buffer = []
    
    def process_with_feedback(self, query, expected_quality=None):
        result = run_complete_rag_session(query)
        
        if expected_quality:
            # Record feedback for learning
            self.feedback_buffer.append({
                'query': query,
                'strategy_used': result['strategy_used'],
                'actual_quality': result['quality_score'],
                'expected_quality': expected_quality
            })
            
            # Update strategy preferences
            self.update_strategy_weights()
        
        return result
    
    def update_strategy_weights(self):
        # Implement online learning logic
        pass
```

### 3. External Knowledge Base Integration

```python
class ExternalKBRAGAgent:
    def __init__(self, kb_endpoints):
        self.kb_endpoints = kb_endpoints
        self.rag_agent = create_rag_agent_flow()
    
    def enhanced_retrieval(self, query):
        # Combine internal RAG with external KBs
        internal_result = run_complete_rag_session(query)
        
        external_context = []
        for endpoint in self.kb_endpoints:
            external_data = self.query_external_kb(endpoint, query)
            external_context.extend(external_data)
        
        # Merge and re-rank results
        enhanced_result = self.merge_contexts(
            internal_result, 
            external_context
        )
        
        return enhanced_result
```

## Performance Optimization

### 1. Caching Strategies

```python
from functools import lru_cache
import pickle

class CachedRAGAgent:
    def __init__(self):
        self.embedding_cache = {}
        self.strategy_cache = {}
    
    @lru_cache(maxsize=1000)
    def cached_query_analysis(self, query):
        return self.analyzer.analyze_query(query)
    
    def cached_embedding(self, text):
        if text not in self.embedding_cache:
            self.embedding_cache[text] = get_embedding(text)
        return self.embedding_cache[text]
    
    def save_cache(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'embeddings': self.embedding_cache,
                'strategies': self.strategy_cache
            }, f)
```

### 2. Batch Optimization

```python
class BatchOptimizedRAG:
    def __init__(self):
        self.batch_size = 10
        self.pending_queries = []
    
    def add_query(self, query, callback):
        self.pending_queries.append((query, callback))
        
        if len(self.pending_queries) >= self.batch_size:
            self.process_batch()
    
    def process_batch(self):
        queries = [q for q, _ in self.pending_queries]
        callbacks = [cb for _, cb in self.pending_queries]
        
        # Batch process embeddings
        embeddings = get_embeddings_batch(queries)
        
        # Process each query with pre-computed embeddings
        for query, callback, embedding in zip(queries, callbacks, embeddings):
            result = self.process_with_embedding(query, embedding)
            callback(result)
        
        self.pending_queries = []
```

### 3. Async Processing

```python
import asyncio
from pocketflow import AsyncFlow

class AsyncRAGAgent:
    def __init__(self):
        self.async_flow = self.create_async_flow()
    
    async def process_query_async(self, query):
        shared = {
            "query": query,
            "session_start_time": time.time()
        }
        
        result = await self.async_flow.run_async(shared)
        return shared
    
    async def process_multiple_queries(self, queries):
        tasks = [self.process_query_async(q) for q in queries]
        results = await asyncio.gather(*tasks)
        return results
```

## Error Handling and Debugging

### 1. Comprehensive Error Handling

```python
from contextlib import contextmanager

@contextmanager
def rag_error_handling():
    try:
        yield
    except OpenAIAPIError as e:
        logger.error(f"OpenAI API error: {e}")
        # Implement fallback behavior
        raise RAGProcessingError("LLM service unavailable")
    except FAISSIndexError as e:
        logger.error(f"Index error: {e}")
        # Rebuild index or use fallback
        raise RAGProcessingError("Document index corrupted")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise RAGProcessingError(f"System error: {str(e)}")

# Usage
with rag_error_handling():
    result = run_complete_rag_session(query)
```

### 2. Debug Mode

```python
class DebugRAGAgent:
    def __init__(self, debug=False):
        self.debug = debug
        self.debug_info = []
    
    def process_query(self, query):
        if self.debug:
            self.debug_info = []
            self.debug_log("Starting query processing", {"query": query})
        
        # Query analysis with debug info
        features = self.analyze_with_debug(query)
        
        # Strategy selection with debug info
        selection = self.select_strategy_with_debug(features)
        
        # Continue with debug logging...
        
        if self.debug:
            return {
                "result": result,
                "debug_info": self.debug_info
            }
        
        return result
    
    def debug_log(self, message, data=None):
        if self.debug:
            self.debug_info.append({
                "timestamp": time.time(),
                "message": message,
                "data": data
            })
```

## Testing and Validation

### 1. Custom Test Cases

```python
import unittest
from test_system import TestSystemIntegration

class CustomRAGTests(TestSystemIntegration):
    def test_domain_specific_queries(self):
        """Test domain-specific query handling"""
        domain_queries = [
            "Explain quantum entanglement",
            "How does CRISPR gene editing work?",
            "What is the difference between REST and GraphQL?"
        ]
        
        for query in domain_queries:
            result = run_complete_rag_session(query)
            self.assertGreater(result['quality_score'], 0.7)
            self.assertIn(result['strategy_used'], [
                'hybrid_search', 'multi_step_retrieval'
            ])
    
    def test_custom_strategy_selection(self):
        """Test custom strategy selection logic"""
        # Your custom tests here
        pass
```

### 2. Performance Benchmarking

```python
class PerformanceBenchmark:
    def __init__(self):
        self.metrics = {}
    
    def benchmark_strategies(self, test_queries):
        results = {}
        
        for strategy_name in STRATEGY_REGISTRY.keys():
            strategy_times = []
            strategy_qualities = []
            
            for query in test_queries:
                start_time = time.time()
                # Force specific strategy usage
                result = self.run_with_strategy(query, strategy_name)
                execution_time = time.time() - start_time
                
                strategy_times.append(execution_time)
                strategy_qualities.append(result['quality_score'])
            
            results[strategy_name] = {
                'avg_time': np.mean(strategy_times),
                'avg_quality': np.mean(strategy_qualities),
                'throughput': len(test_queries) / sum(strategy_times)
            }
        
        return results
```

## Production Deployment

### 1. Configuration Management

```python
# production_config.py
import os

PRODUCTION_CONFIG = {
    'openai_api_key': os.environ['OPENAI_API_KEY'],
    'redis_url': os.environ.get('REDIS_URL'),
    'monitoring_endpoint': os.environ.get('MONITORING_URL'),
    'log_level': os.environ.get('LOG_LEVEL', 'INFO'),
    
    'performance_thresholds': {
        'max_response_time': 30,
        'min_quality_score': 0.7,
        'max_retries': 3
    },
    
    'scaling_config': {
        'max_concurrent_requests': 100,
        'cache_size': 10000,
        'batch_size': 10
    }
}
```

### 2. Monitoring Integration

```python
import logging
import time
from prometheus_client import Counter, Histogram, Gauge

# Metrics
query_counter = Counter('rag_queries_total', 'Total queries processed')
response_time = Histogram('rag_response_time_seconds', 'Response time')
quality_gauge = Gauge('rag_quality_score', 'Average quality score')

class ProductionRAGAgent:
    def __init__(self, config):
        self.config = config
        self.setup_logging()
        self.setup_monitoring()
    
    def process_query(self, query):
        query_counter.inc()
        
        with response_time.time():
            try:
                result = run_complete_rag_session(query)
                quality_gauge.set(result['quality_score'])
                
                self.log_success(query, result)
                return result
                
            except Exception as e:
                self.log_error(query, e)
                raise
    
    def setup_logging(self):
        logging.basicConfig(
            level=self.config['log_level'],
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def log_success(self, query, result):
        logging.info(f"Query processed successfully", extra={
            'query_length': len(query),
            'strategy_used': result['strategy_used'],
            'quality_score': result['quality_score'],
            'execution_time': result['execution_time']
        })
```

This comprehensive developer guide covers the main aspects of integrating, customizing, and deploying the Intelligent RAG Agent system. For specific implementation details, refer to the source code and additional documentation files.