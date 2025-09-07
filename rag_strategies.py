"""
RAG Strategies Module for Intelligent RAG Agent

This module implements multiple retrieval-augmented generation strategies:
- SimpleRetrievalStrategy: Basic semantic search
- HybridSearchStrategy: Combines semantic + keyword search  
- MultiStepRetrievalStrategy: Multiple rounds of retrieval
- QueryDecompositionStrategy: Breaks complex queries into parts
- ContextualRefinementStrategy: Iterative refinement based on context
- MultiDocumentSynthesisStrategy: Synthesizes from multiple diverse sources
"""

import numpy as np
import faiss
import re
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod
from config import STRATEGY_CONFIG, DOCUMENT_CONFIG
from utils import get_embedding, call_llm, fixed_size_chunk

@dataclass
class RetrievalResult:
    """Result of a retrieval operation"""
    documents: List[str]
    scores: List[float]
    metadata: Dict[str, Any]
    strategy_used: str
    confidence: float

class BaseRAGStrategy(ABC):
    """Abstract base class for all RAG strategies"""
    
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config
        self.index = None
        self.document_store = []
        self.embeddings = None
    
    @abstractmethod
    def retrieve(self, query: str, query_features: Any, context: Optional[Dict] = None) -> RetrievalResult:
        """Retrieve relevant documents for the given query"""
        pass
    
    def setup_index(self, documents: List[str], embeddings: np.ndarray = None):
        """Setup the search index with documents and embeddings"""
        # Chunk documents if needed
        all_chunks = []
        for doc in documents:
            chunks = fixed_size_chunk(doc, DOCUMENT_CONFIG['chunking']['chunk_size'])
            all_chunks.extend(chunks)
        
        self.document_store = all_chunks
        
        # Generate embeddings if not provided
        if embeddings is None:
            print(f"🔍 Generating embeddings for {len(all_chunks)} document chunks...")
            embeddings = []
            for chunk in all_chunks:
                embeddings.append(get_embedding(chunk))
            embeddings = np.array(embeddings, dtype=np.float32)
        
        self.embeddings = embeddings
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        
        print(f"✅ {self.name} index created with {len(all_chunks)} chunks")

class SimpleRetrievalStrategy(BaseRAGStrategy):
    """Basic semantic similarity retrieval strategy"""
    
    def __init__(self):
        super().__init__("Simple Retrieval", STRATEGY_CONFIG["simple_retrieval"])
    
    def retrieve(self, query: str, query_features: Any, context: Optional[Dict] = None) -> RetrievalResult:
        """Perform basic semantic retrieval"""
        print(f"🔍 {self.name}: Performing semantic search...")
        
        # Get query embedding
        query_embedding = np.array([get_embedding(query)], dtype=np.float32)
        
        # Search index
        k = self.config['retrieval_k']
        distances, indices = self.index.search(query_embedding, k)
        
        # Get documents and scores
        documents = [self.document_store[idx] for idx in indices[0]]
        scores = [float(1 / (1 + dist)) for dist in distances[0]]  # Convert distance to similarity
        
        # Filter by similarity threshold
        threshold = self.config['similarity_threshold']
        filtered_docs = []
        filtered_scores = []
        
        for doc, score in zip(documents, scores):
            if score >= threshold:
                filtered_docs.append(doc)
                filtered_scores.append(score)
        
        confidence = max(filtered_scores) if filtered_scores else 0.0
        
        return RetrievalResult(
            documents=filtered_docs,
            scores=filtered_scores,
            metadata={'query_embedding_used': True, 'threshold_applied': threshold},
            strategy_used=self.name,
            confidence=confidence
        )

class HybridSearchStrategy(BaseRAGStrategy):
    """Combines semantic similarity with keyword matching"""
    
    def __init__(self):
        super().__init__("Hybrid Search", STRATEGY_CONFIG["hybrid_search"])
        self.keyword_index = {}
    
    def setup_index(self, documents: List[str], embeddings: np.ndarray = None):
        """Setup both semantic and keyword indices"""
        super().setup_index(documents, embeddings)
        
        # Build keyword index
        print(f"🔍 Building keyword index for {self.name}...")
        for i, doc in enumerate(self.document_store):
            words = re.findall(r'\b\w+\b', doc.lower())
            for word in words:
                if word not in self.keyword_index:
                    self.keyword_index[word] = []
                self.keyword_index[word].append(i)
    
    def retrieve(self, query: str, query_features: Any, context: Optional[Dict] = None) -> RetrievalResult:
        """Perform hybrid semantic + keyword retrieval"""
        print(f"🔍 {self.name}: Combining semantic and keyword search...")
        
        k = self.config['retrieval_k']
        semantic_weight = self.config['semantic_weight']
        keyword_weight = self.config['keyword_weight']
        
        # Semantic search
        query_embedding = np.array([get_embedding(query)], dtype=np.float32)
        distances, indices = self.index.search(query_embedding, k * 2)  # Get more candidates
        
        semantic_scores = {}
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            semantic_scores[idx] = 1 / (1 + dist)
        
        # Keyword search
        query_words = re.findall(r'\b\w+\b', query.lower())
        keyword_scores = {}
        
        for word in query_words:
            if word in self.keyword_index:
                for doc_idx in self.keyword_index[word]:
                    if doc_idx not in keyword_scores:
                        keyword_scores[doc_idx] = 0
                    keyword_scores[doc_idx] += 1 / len(query_words)
        
        # Combine scores
        combined_scores = {}
        all_indices = set(semantic_scores.keys()) | set(keyword_scores.keys())
        
        for idx in all_indices:
            sem_score = semantic_scores.get(idx, 0)
            kw_score = keyword_scores.get(idx, 0)
            combined_scores[idx] = (semantic_weight * sem_score + keyword_weight * kw_score)
        
        # Get top k results
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        
        documents = [self.document_store[idx] for idx, _ in sorted_results]
        scores = [score for _, score in sorted_results]
        
        confidence = max(scores) if scores else 0.0
        
        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={'semantic_weight': semantic_weight, 'keyword_weight': keyword_weight},
            strategy_used=self.name,
            confidence=confidence
        )

class MultiStepRetrievalStrategy(BaseRAGStrategy):
    """Performs multiple rounds of retrieval to build comprehensive context"""
    
    def __init__(self):
        super().__init__("Multi-step Retrieval", STRATEGY_CONFIG["multi_step_retrieval"])
    
    def retrieve(self, query: str, query_features: Any, context: Optional[Dict] = None) -> RetrievalResult:
        """Perform multi-step retrieval process"""
        print(f"🔍 {self.name}: Executing multi-step retrieval...")
        
        max_steps = self.config['steps_max']
        k_per_step = self.config['retrieval_k']
        
        all_documents = []
        all_scores = []
        retrieval_steps = []
        
        # Step 1: Initial retrieval based on original query
        current_query = query
        for step in range(max_steps):
            print(f"   Step {step + 1}: Searching for '{current_query[:50]}...'")
            
            query_embedding = np.array([get_embedding(current_query)], dtype=np.float32)
            distances, indices = self.index.search(query_embedding, k_per_step)
            
            step_docs = [self.document_store[idx] for idx in indices[0]]
            step_scores = [1 / (1 + dist) for dist in distances[0]]
            
            # Avoid duplicates
            for doc, score in zip(step_docs, step_scores):
                if doc not in all_documents:
                    all_documents.append(doc)
                    all_scores.append(score)
            
            retrieval_steps.append({
                'step': step + 1,
                'query': current_query,
                'documents_found': len(step_docs)
            })
            
            # Generate next query based on current results (if not last step)
            if step < max_steps - 1 and step_docs:
                current_query = self._generate_followup_query(query, step_docs[0])
        
        # Sort by scores and limit results
        doc_score_pairs = list(zip(all_documents, all_scores))
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
        doc_score_pairs = doc_score_pairs[:k_per_step * 2]  # Keep more results from multi-step
        
        documents = [doc for doc, _ in doc_score_pairs]
        scores = [score for _, score in doc_score_pairs]
        
        confidence = max(scores) if scores else 0.0
        
        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={'steps_executed': len(retrieval_steps), 'retrieval_steps': retrieval_steps},
            strategy_used=self.name,
            confidence=confidence
        )
    
    def _generate_followup_query(self, original_query: str, context_doc: str) -> str:
        """Generate a follow-up query based on context"""
        prompt = f"""Based on the original query and the retrieved context, generate a follow-up search query to find additional relevant information.

Original query: {original_query}
Retrieved context: {context_doc[:500]}...

Generate a focused follow-up query (max 20 words):"""
        
        try:
            followup = call_llm(prompt).strip()
            return followup if followup else original_query
        except:
            return original_query

class QueryDecompositionStrategy(BaseRAGStrategy):
    """Decomposes complex queries into simpler sub-queries"""
    
    def __init__(self):
        super().__init__("Query Decomposition", STRATEGY_CONFIG["query_decomposition"])
    
    def retrieve(self, query: str, query_features: Any, context: Optional[Dict] = None) -> RetrievalResult:
        """Decompose query and retrieve for each sub-query"""
        print(f"🔍 {self.name}: Decomposing complex query...")
        
        # Decompose the query
        sub_queries = self._decompose_query(query)
        print(f"   Generated {len(sub_queries)} sub-queries")
        
        k_per_query = self.config['retrieval_k']
        all_documents = []
        all_scores = []
        sub_query_results = []
        
        # Retrieve for each sub-query
        for i, sub_query in enumerate(sub_queries):
            print(f"   Sub-query {i+1}: {sub_query}")
            
            query_embedding = np.array([get_embedding(sub_query)], dtype=np.float32)
            distances, indices = self.index.search(query_embedding, k_per_query)
            
            sub_docs = [self.document_store[idx] for idx in indices[0]]
            sub_scores = [1 / (1 + dist) for dist in distances[0]]
            
            sub_query_results.append({
                'sub_query': sub_query,
                'documents': sub_docs,
                'scores': sub_scores
            })
            
            # Add to combined results (avoid duplicates)
            for doc, score in zip(sub_docs, sub_scores):
                if doc not in all_documents:
                    all_documents.append(doc)
                    all_scores.append(score * (1.0 - i * 0.1))  # Slight preference for earlier sub-queries
        
        # Sort and limit results
        doc_score_pairs = list(zip(all_documents, all_scores))
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
        doc_score_pairs = doc_score_pairs[:k_per_query * 3]  # More results for decomposed query
        
        documents = [doc for doc, _ in doc_score_pairs]
        scores = [score for _, score in doc_score_pairs]
        
        confidence = max(scores) if scores else 0.0
        
        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={'sub_queries': sub_queries, 'sub_query_results': len(sub_query_results)},
            strategy_used=self.name,
            confidence=confidence
        )
    
    def _decompose_query(self, query: str) -> List[str]:
        """Decompose a complex query into simpler sub-queries"""
        prompt = f"""Decompose this complex query into 2-4 simpler, focused sub-queries that together would help answer the original question.

Original query: {query}

Generate sub-queries (one per line):"""
        
        try:
            response = call_llm(prompt).strip()
            sub_queries = [line.strip() for line in response.split('\n') if line.strip()]
            # Filter out numbered lines and clean up
            cleaned_queries = []
            for sq in sub_queries:
                cleaned = re.sub(r'^\d+\.?\s*', '', sq).strip()
                if cleaned and len(cleaned) > 10:
                    cleaned_queries.append(cleaned)
            
            return cleaned_queries[:self.config['max_subqueries']] if cleaned_queries else [query]
        except:
            return [query]

class ContextualRefinementStrategy(BaseRAGStrategy):
    """Iteratively refines retrieval based on previous results and context"""
    
    def __init__(self):
        super().__init__("Contextual Refinement", STRATEGY_CONFIG["contextual_refinement"])
    
    def retrieve(self, query: str, query_features: Any, context: Optional[Dict] = None) -> RetrievalResult:
        """Perform iterative contextual refinement"""
        print(f"🔍 {self.name}: Iterative context-aware retrieval...")
        
        k = self.config['retrieval_k']
        max_iterations = self.config['refinement_iterations']
        relevance_threshold = self.config['relevance_threshold']
        
        all_documents = []
        all_scores = []
        refinement_history = []
        
        current_query = query
        conversation_context = context.get('history', []) if context else []
        
        for iteration in range(max_iterations):
            print(f"   Refinement {iteration + 1}: {current_query[:50]}...")
            
            # Add conversation context to query if available
            contextual_query = self._add_context_to_query(current_query, conversation_context)
            
            query_embedding = np.array([get_embedding(contextual_query)], dtype=np.float32)
            distances, indices = self.index.search(query_embedding, k)
            
            iter_docs = [self.document_store[idx] for idx in indices[0]]
            iter_scores = [1 / (1 + dist) for dist in distances[0]]
            
            # Check if results meet relevance threshold
            relevant_docs = []
            relevant_scores = []
            for doc, score in zip(iter_docs, iter_scores):
                if score >= relevance_threshold and doc not in all_documents:
                    relevant_docs.append(doc)
                    relevant_scores.append(score)
                    all_documents.append(doc)
                    all_scores.append(score)
            
            refinement_history.append({
                'iteration': iteration + 1,
                'query': current_query,
                'relevant_docs_found': len(relevant_docs),
                'avg_score': np.mean(relevant_scores) if relevant_scores else 0
            })
            
            # If we found good results, refine query based on them
            if relevant_docs and iteration < max_iterations - 1:
                current_query = self._refine_query_based_on_results(query, relevant_docs[0])
            elif not relevant_docs:
                print(f"   No relevant documents found in iteration {iteration + 1}")
                break
        
        # Sort and return best results
        if all_documents:
            doc_score_pairs = list(zip(all_documents, all_scores))
            doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
            documents = [doc for doc, _ in doc_score_pairs]
            scores = [score for _, score in doc_score_pairs]
        else:
            documents, scores = [], []
        
        confidence = max(scores) if scores else 0.0
        
        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={'refinement_iterations': len(refinement_history), 'history': refinement_history},
            strategy_used=self.name,
            confidence=confidence
        )
    
    def _add_context_to_query(self, query: str, context: List[str]) -> str:
        """Add conversational context to query for better retrieval"""
        if not context:
            return query
        
        # Use recent context (last 2-3 exchanges)
        recent_context = context[-3:] if len(context) > 3 else context
        context_str = " ".join(recent_context)
        
        return f"{query} [Context: {context_str[:200]}...]"
    
    def _refine_query_based_on_results(self, original_query: str, result_doc: str) -> str:
        """Refine the query based on retrieved results"""
        prompt = f"""Based on the original query and this retrieved document, generate a refined search query to find additional complementary information.

Original query: {original_query}
Retrieved document: {result_doc[:400]}...

Refined query (max 25 words):"""
        
        try:
            refined = call_llm(prompt).strip()
            return refined if refined else original_query
        except:
            return original_query

class MultiDocumentSynthesisStrategy(BaseRAGStrategy):
    """Retrieves diverse documents and synthesizes comprehensive responses"""
    
    def __init__(self):
        super().__init__("Multi-document Synthesis", STRATEGY_CONFIG["multi_document_synthesis"])
    
    def retrieve(self, query: str, query_features: Any, context: Optional[Dict] = None) -> RetrievalResult:
        """Retrieve diverse documents for comprehensive synthesis"""
        print(f"🔍 {self.name}: Gathering diverse documents for synthesis...")
        
        k = self.config['retrieval_k']
        max_documents = self.config['max_documents']
        diversity_threshold = 0.8  # Similarity threshold for diversity
        
        # Initial broad retrieval
        query_embedding = np.array([get_embedding(query)], dtype=np.float32)
        distances, indices = self.index.search(query_embedding, max_documents)
        
        # Implement diversity selection (MMR-like approach)
        selected_docs = []
        selected_indices = []
        selected_scores = []
        
        candidate_docs = [(self.document_store[idx], idx, 1/(1+dist)) 
                         for idx, dist in zip(indices[0], distances[0])]
        
        # Select first document (highest relevance)
        if candidate_docs:
            doc, idx, score = candidate_docs[0]
            selected_docs.append(doc)
            selected_indices.append(idx)
            selected_scores.append(score)
        
        # Select diverse documents
        for doc, idx, score in candidate_docs[1:]:
            if len(selected_docs) >= k:
                break
            
            # Check diversity against already selected documents
            is_diverse = True
            doc_embedding = self.embeddings[idx]
            
            for selected_idx in selected_indices:
                selected_embedding = self.embeddings[selected_idx]
                similarity = np.dot(doc_embedding, selected_embedding) / (
                    np.linalg.norm(doc_embedding) * np.linalg.norm(selected_embedding)
                )
                
                if similarity > diversity_threshold:
                    is_diverse = False
                    break
            
            if is_diverse:
                selected_docs.append(doc)
                selected_indices.append(idx)
                selected_scores.append(score)
        
        # If we don't have enough diverse documents, add more based on relevance
        while len(selected_docs) < k and len(selected_docs) < len(candidate_docs):
            for doc, idx, score in candidate_docs:
                if len(selected_docs) >= k:
                    break
                if idx not in selected_indices:
                    selected_docs.append(doc)
                    selected_indices.append(idx)
                    selected_scores.append(score)
        
        confidence = max(selected_scores) if selected_scores else 0.0
        
        return RetrievalResult(
            documents=selected_docs,
            scores=selected_scores,
            metadata={
                'diversity_threshold': diversity_threshold,
                'documents_considered': len(candidate_docs),
                'synthesis_ready': True
            },
            strategy_used=self.name,
            confidence=confidence
        )


# Strategy Registry
STRATEGY_REGISTRY = {
    'simple_retrieval': SimpleRetrievalStrategy,
    'hybrid_search': HybridSearchStrategy,
    'multi_step_retrieval': MultiStepRetrievalStrategy,
    'query_decomposition': QueryDecompositionStrategy,
    'contextual_refinement': ContextualRefinementStrategy,
    'multi_document_synthesis': MultiDocumentSynthesisStrategy
}

def get_strategy(strategy_name: str) -> BaseRAGStrategy:
    """Get a strategy instance by name"""
    if strategy_name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(STRATEGY_REGISTRY.keys())}")
    
    return STRATEGY_REGISTRY[strategy_name]()

# Testing function
def test_strategies():
    """Test all RAG strategies with sample data"""
    from config import SAMPLE_DOCUMENTS
    
    print("🧪 Testing RAG Strategies")
    print("=" * 60)
    
    # Prepare test documents
    test_docs = [doc['content'] for doc in SAMPLE_DOCUMENTS]
    
    test_queries = [
        "What is machine learning?",
        "Compare transformers and RNNs",
        "How does renewable energy affect developing countries economically?"
    ]
    
    for strategy_name in STRATEGY_REGISTRY.keys():
        print(f"\n🔍 Testing {strategy_name}")
        print("-" * 40)
        
        try:
            strategy = get_strategy(strategy_name)
            strategy.setup_index(test_docs)
            
            for query in test_queries:
                print(f"\nQuery: {query}")
                result = strategy.retrieve(query, None)
                print(f"Documents found: {len(result.documents)}")
                print(f"Confidence: {result.confidence:.3f}")
                if result.documents:
                    print(f"Top result: {result.documents[0][:100]}...")
        
        except Exception as e:
            print(f"Error testing {strategy_name}: {e}")

if __name__ == "__main__":
    test_strategies()