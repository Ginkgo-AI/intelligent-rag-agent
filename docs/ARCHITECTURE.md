# Intelligent RAG Agent Architecture

## Overview

The Intelligent RAG Agent is built on PocketFlow's workflow orchestration framework and implements a sophisticated multi-strategy approach to retrieval-augmented generation. The system automatically analyzes queries and selects the optimal RAG strategy based on query characteristics.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Intelligent RAG Agent                        │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────────┐  │
│  │Query Input  │→ │Query Analyzer│→ │Strategy Selector       │  │
│  └─────────────┘  └──────────────┘  └────────────────────────┘  │
│                           │                     │               │
│                           ▼                     ▼               │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                RAG Strategy Executor                        │ │
│  │  ┌───────────────┐ ┌──────────────┐ ┌──────────────────┐   │ │
│  │  │Simple         │ │Multi-step    │ │Query             │   │ │
│  │  │Retrieval      │ │Retrieval     │ │Decomposition     │   │ │
│  │  └───────────────┘ └──────────────┘ └──────────────────┘   │ │
│  │  ┌───────────────┐ ┌──────────────┐ ┌──────────────────┐   │ │
│  │  │Hybrid         │ │Contextual    │ │Multi-document    │   │ │
│  │  │Search         │ │Refinement    │ │Synthesis         │   │ │
│  │  └───────────────┘ └──────────────┘ └──────────────────┘   │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                           │                                     │
│                           ▼                                     │
│  ┌─────────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │Response         │← │Quality       │← │Retrieved Context │   │
│  │Generator        │  │Assessor      │  │                  │   │
│  └─────────────────┘  └──────────────┘  └──────────────────┘   │
│                           │                                     │
│                           ▼                                     │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │              Performance Tracker                            │ │
│  └─────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

## Core Components

### 1. Query Analysis Engine (`query_analyzer.py`)

**Purpose**: Analyzes incoming queries to extract features for strategy selection.

**Key Features**:
- Complexity assessment based on length, entities, technical content, and syntax
- Named entity recognition and technical domain detection
- Query type classification (factual, comparative, analytical, etc.)
- Intent analysis (educational, problem-solving, decision support)
- Confidence scoring for analysis quality

**Metrics Calculated**:
- `complexity_score`: 0.0 (simple) to 1.0 (complex)
- `entities`: List of identified named entities
- `technical_domains`: Detected technical areas (AI, ML, science, etc.)
- `query_type`: Classification (factual, comparative, analytical, procedural, causal)
- `intent`: User's apparent goal (educational, problem_solving, decision_support, etc.)

### 2. Strategy Selection Engine (`strategy_selector.py`)

**Purpose**: Selects optimal RAG strategy based on query characteristics and performance history.

**Decision Factors**:
- Query complexity and structure
- Entity count and technical domains
- Presence of comparative or conjunctive language
- Historical performance data
- Conversation context

**Strategy Selection Logic**:
```python
def select_strategy(query_features, context):
    scores = {}
    for strategy in strategies:
        score = base_weight[strategy]
        score += rule_based_bonus(strategy, query_features)
        score *= performance_multiplier(strategy)
        score += context_adjustment(strategy, context)
    return highest_scoring_strategy
```

### 3. RAG Strategy Implementations (`rag_strategies.py`)

**Base Strategy Interface**:
```python
class BaseRAGStrategy:
    def setup_index(documents, embeddings)
    def retrieve(query, query_features, context) -> RetrievalResult
```

**Available Strategies**:

#### Simple Retrieval Strategy
- **Use Case**: Basic factual queries with low complexity
- **Method**: Semantic similarity search using embeddings
- **Strengths**: Fast, reliable for straightforward questions
- **Triggers**: Complexity < 0.3, few entities, factual queries

#### Hybrid Search Strategy
- **Use Case**: Technical queries requiring both semantic and keyword matching
- **Method**: Combines embedding similarity with keyword overlap
- **Strengths**: Better for domain-specific terminology
- **Triggers**: Technical domains present, moderate complexity

#### Multi-step Retrieval Strategy
- **Use Case**: Comparative and analytical queries requiring multiple information sources
- **Method**: Iterative retrieval with query refinement between steps
- **Strengths**: Comprehensive context building
- **Triggers**: Comparative language, high complexity, analytical queries

#### Query Decomposition Strategy
- **Use Case**: Complex multi-part queries
- **Method**: Breaks complex queries into simpler sub-queries
- **Strengths**: Handles compound questions effectively
- **Triggers**: Conjunctive language, high complexity, multi-part structure

#### Contextual Refinement Strategy
- **Use Case**: Queries benefiting from iterative context building
- **Method**: Refines search based on initial results and conversation history
- **Strengths**: Adaptive to conversation context
- **Triggers**: Conversation history present, moderate complexity

#### Multi-document Synthesis Strategy
- **Use Case**: Queries requiring comprehensive analysis from diverse sources
- **Method**: Retrieves diverse documents and synthesizes comprehensive responses
- **Strengths**: Thorough coverage of complex topics
- **Triggers**: Very high complexity, synthesis keywords, analytical intent

### 4. PocketFlow Workflow Orchestration (`nodes.py`, `flow.py`)

**Workflow Nodes**:

1. **QueryAnalysisNode**: Extracts query features
2. **StrategySelectionNode**: Chooses optimal strategy
3. **DocumentIndexingNode**: Sets up document indices (initialization)
4. **RAGExecutionNode**: Executes selected strategy with fallbacks
5. **ResponseGenerationNode**: Generates contextual responses
6. **QualityAssessmentNode**: Evaluates response quality
7. **PerformanceTrackingNode**: Records metrics for improvement

**Flow Control**:
```
Query → Analysis → Strategy Selection → RAG Execution
                                            ↓
Performance ← Quality ← Response ← Retrieved Context
Tracking    Assessment  Generation
```

**Conditional Flows**:
- Low quality retrieval → Strategy fallback
- Poor response quality → Retry with different strategy
- Acceptable quality → Continue to completion

### 5. Quality Assessment System (`utils.py`)

**Quality Metrics**:
- **Completeness**: Does the response fully address the query?
- **Relevance**: How well does the response match the query intent?
- **Accuracy**: Basic consistency and factual reliability indicators

**Assessment Method**:
```python
quality_score = (
    completeness * 0.4 +
    relevance * 0.4 +
    accuracy * 0.2
)
```

**Thresholds**:
- Excellent: ≥ 0.9
- Good: ≥ 0.75
- Acceptable: ≥ 0.6
- Poor: < 0.6

### 6. Performance Tracking and Optimization

**Tracked Metrics**:
- Strategy success rates
- Average response quality by strategy
- Execution times
- User satisfaction indicators (when available)

**Adaptive Learning**:
- Strategy selection improves based on historical performance
- Underperforming strategies receive lower selection weights
- Context-aware adjustments based on conversation patterns

## Data Flow

### Document Indexing (Initialization)
```
Raw Documents → Chunking → Embedding Generation → FAISS Index Creation
```

### Query Processing (Runtime)
```
User Query → Feature Extraction → Strategy Selection → Document Retrieval → Response Generation → Quality Assessment → Performance Logging
```

## Configuration and Extensibility

### Strategy Configuration
Each strategy has configurable parameters in `config.py`:
- Retrieval thresholds
- Complexity triggers
- Performance weights
- Fallback behaviors

### Adding New Strategies
1. Inherit from `BaseRAGStrategy`
2. Implement `retrieve()` method
3. Add to `STRATEGY_REGISTRY`
4. Configure selection rules in `StrategySelector`

### Custom Document Processing
- Support for different chunking strategies
- Configurable embedding models
- Multiple index types (FAISS variants)

## Performance Characteristics

### Latency Breakdown
- Query Analysis: ~0.1-0.3s
- Strategy Selection: ~0.01-0.05s  
- Document Retrieval: ~0.1-1.0s (varies by strategy)
- Response Generation: ~1-5s (LLM dependent)
- Quality Assessment: ~0.1-0.2s

### Scalability
- Document Index: Supports 10K+ documents with approximate search
- Concurrent Queries: Stateless design enables horizontal scaling
- Memory Usage: ~1GB RAM for 10K documents with embeddings

### Reliability
- Graceful degradation with strategy fallbacks
- Error handling at each workflow stage
- Configurable retry mechanisms
- Performance monitoring and alerting

## Security and Privacy

### Data Handling
- No persistent storage of user queries by default
- Configurable data retention policies
- Support for local embedding models

### API Security
- OpenAI API key management
- Rate limiting considerations
- Timeout handling for external services

## Monitoring and Observability

### Logging
- Structured logging with configurable levels
- Performance metrics logging
- Error tracking and alerting

### Metrics
- Strategy selection accuracy
- Response quality trends
- System performance metrics
- User satisfaction indicators

### Debugging
- Detailed execution traces
- Strategy selection reasoning
- Quality assessment breakdowns
- Performance bottleneck identification