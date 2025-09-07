"""
Configuration for the Intelligent RAG Agent
"""

# Strategy Selection Configuration
STRATEGY_CONFIG = {
    "simple_retrieval": {
        "complexity_threshold": 0.3,
        "entity_count_max": 2,
        "query_length_max": 50,
        "retrieval_k": 3,
        "similarity_threshold": 0.7
    },
    "hybrid_search": {
        "complexity_threshold": 0.5,
        "entity_count_range": (2, 5),
        "technical_terms_min": 1,
        "retrieval_k": 5,
        "semantic_weight": 0.7,
        "keyword_weight": 0.3
    },
    "multi_step_retrieval": {
        "complexity_threshold": 0.6,
        "entity_count_min": 3,
        "comparative_keywords": ["compare", "versus", "vs", "difference", "contrast"],
        "steps_max": 4,
        "retrieval_k": 3
    },
    "query_decomposition": {
        "complexity_threshold": 0.7,
        "conjunction_keywords": ["and", "also", "furthermore", "additionally", "plus"],
        "multi_part_indicators": ["?", "how", "what", "why", "when", "where"],
        "max_subqueries": 5,
        "retrieval_k": 2
    },
    "contextual_refinement": {
        "context_history_min": 1,
        "relevance_threshold": 0.6,
        "refinement_iterations": 3,
        "retrieval_k": 4
    },
    "multi_document_synthesis": {
        "complexity_threshold": 0.8,
        "document_diversity_min": 3,
        "synthesis_keywords": ["comprehensive", "overall", "complete", "thorough"],
        "retrieval_k": 8,
        "max_documents": 10
    }
}

# Query Analysis Configuration
QUERY_ANALYSIS_CONFIG = {
    "complexity_features": {
        "length_weight": 0.2,
        "entity_weight": 0.3,
        "technical_weight": 0.2,
        "syntactic_weight": 0.3
    },
    "entity_recognition": {
        "min_confidence": 0.8,
        "technical_domains": ["technology", "science", "medicine", "engineering", "mathematics"],
        "max_entities": 10
    },
    "readability_metrics": {
        "flesch_kincaid_weight": 0.4,
        "automated_readability_weight": 0.3,
        "coleman_liau_weight": 0.3
    }
}

# Quality Assessment Configuration
QUALITY_CONFIG = {
    "thresholds": {
        "minimum_acceptable": 0.6,
        "good_quality": 0.75,
        "excellent_quality": 0.9
    },
    "factors": {
        "completeness_weight": 0.4,
        "relevance_weight": 0.4,
        "accuracy_weight": 0.2
    },
    "fallback_strategies": {
        "low_quality_threshold": 0.5,
        "retry_limit": 2,
        "escalation_strategies": ["hybrid_search", "multi_step_retrieval", "query_decomposition"]
    }
}

# Document Processing Configuration
DOCUMENT_CONFIG = {
    "chunking": {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "max_chunks_per_doc": 50
    },
    "indexing": {
        "index_type": "faiss",
        "dimension": 1536,  # OpenAI ada-002 embedding dimension
        "metric": "cosine"
    },
    "embedding": {
        "model": "text-embedding-ada-002",
        "batch_size": 100,
        "timeout": 30
    }
}

# LLM Configuration
LLM_CONFIG = {
    "model": "gpt-4o",
    "temperature": 0.1,
    "max_tokens": 1000,
    "timeout": 60,
    "fallback_models": ["gpt-4", "gpt-3.5-turbo"]
}

# Performance Monitoring Configuration
MONITORING_CONFIG = {
    "track_metrics": True,
    "log_level": "INFO",
    "save_interactions": True,
    "metrics_file": "rag_metrics.json",
    "performance_thresholds": {
        "response_time_max": 30,  # seconds
        "success_rate_min": 0.85,
        "user_satisfaction_min": 0.8
    }
}

# Sample Documents for Testing
SAMPLE_DOCUMENTS = [
    {
        "title": "Introduction to Machine Learning",
        "content": """Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn patterns from data without being explicitly programmed. The main types include supervised learning (using labeled training data), unsupervised learning (finding patterns in unlabeled data), and reinforcement learning (learning through interaction with an environment). Key algorithms include linear regression, decision trees, neural networks, and support vector machines. Applications span image recognition, natural language processing, recommendation systems, and predictive analytics."""
    },
    {
        "title": "Transformer Architecture Deep Dive",
        "content": """Transformers revolutionized deep learning through the attention mechanism, enabling parallel processing and better handling of long-range dependencies compared to RNNs. The architecture consists of encoder-decoder blocks with multi-head self-attention, position encoding, and feed-forward networks. Key innovations include scaled dot-product attention, residual connections, and layer normalization. This architecture enables models like BERT, GPT, and T5 to achieve state-of-the-art results in natural language processing tasks. The attention mechanism allows the model to focus on relevant parts of the input sequence when generating each output token."""
    },
    {
        "title": "Renewable Energy Economic Impact",
        "content": """Renewable energy technologies have complex economic implications for both developed and developing nations. Initial capital costs are high, but operational costs are typically lower than fossil fuels due to free fuel sources (sun, wind). Developing countries face unique challenges including limited grid infrastructure, financing difficulties, and technology transfer barriers. However, renewable energy can provide energy independence, job creation, and environmental benefits. Long-term economic benefits include reduced healthcare costs from air pollution, energy security, and potential export opportunities. Government policies, subsidies, and international cooperation significantly influence adoption rates and economic outcomes."""
    },
    {
        "title": "Neural Network Architectures Comparison",
        "content": """Different neural network architectures excel at different tasks. Convolutional Neural Networks (CNNs) use convolution operations to process grid-like data such as images, with layers that detect features at different scales. Recurrent Neural Networks (RNNs) process sequential data by maintaining internal state, but suffer from vanishing gradient problems. Long Short-Term Memory (LSTM) networks address this with gating mechanisms. Transformer networks use attention mechanisms for parallel processing and better long-range dependency modeling. Each architecture has specific use cases: CNNs for computer vision, RNNs/LSTMs for time series and basic NLP, and Transformers for advanced language understanding tasks."""
    },
    {
        "title": "AI Ethics and Governance Frameworks",
        "content": """AI ethics frameworks address bias, fairness, transparency, accountability, and privacy in artificial intelligence systems. Key principles include beneficence (doing good), non-maleficence (avoiding harm), autonomy (respecting human agency), justice (fair distribution of benefits and risks), and explicability (ability to understand AI decisions). Major frameworks include IEEE's Ethically Aligned Design, EU's Ethics Guidelines for Trustworthy AI, and UNESCO's AI Ethics Recommendation. Implementation challenges include technical complexity, cultural differences, enforcement mechanisms, and balancing innovation with safety. Organizations must consider stakeholder impact, risk assessment, and continuous monitoring throughout the AI lifecycle."""
    },
    {
        "title": "Quantum Computing Fundamentals",
        "content": """Quantum computing leverages quantum mechanical phenomena like superposition and entanglement to process information differently than classical computers. Quantum bits (qubits) can exist in multiple states simultaneously, enabling parallel computation of exponentially many possibilities. Key algorithms include Shor's algorithm for factoring and Grover's algorithm for search problems. Current challenges include quantum decoherence, error rates, and the need for extreme cooling. Potential applications include cryptography, drug discovery, financial modeling, and optimization problems. Major players include IBM, Google, Microsoft, and various startups, with different approaches like superconducting qubits, trapped ions, and topological qubits."""
    }
]