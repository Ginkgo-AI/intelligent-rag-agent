"""
Utility Functions for Intelligent RAG Agent

This module provides core utility functions used throughout the RAG agent system:
- LLM interaction functions
- Embedding generation
- Text processing utilities
- Quality assessment functions
- Document indexing utilities
- Performance monitoring helpers
"""

import os
import time
import numpy as np
import faiss
import re
from typing import List, Dict, Any, Optional, Tuple
from openai import OpenAI
from config import LLM_CONFIG, DOCUMENT_CONFIG, QUALITY_CONFIG

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("python-dotenv not installed. Using system environment variables only.")

# Initialize OpenAI client
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "your-api-key"))

def call_llm(prompt: str, model: str = None, temperature: float = None, 
             max_tokens: int = None, timeout: int = None) -> str:
    """
    Call the LLM with the given prompt and parameters
    
    Args:
        prompt: The input prompt for the LLM
        model: Model name (defaults to config value)
        temperature: Sampling temperature (defaults to config value)
        max_tokens: Maximum tokens to generate (defaults to config value)
        timeout: Request timeout in seconds (defaults to config value)
        
    Returns:
        str: Generated response from the LLM
        
    Raises:
        Exception: If LLM call fails after retries
    """
    # Use config defaults if not specified
    model = model or LLM_CONFIG['model']
    temperature = temperature if temperature is not None else LLM_CONFIG['temperature']
    max_tokens = max_tokens or LLM_CONFIG['max_tokens']
    timeout = timeout or LLM_CONFIG['timeout']
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout
        )
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        print(f"❌ LLM call failed with {model}: {e}")
        
        # Try fallback models
        for fallback_model in LLM_CONFIG.get('fallback_models', []):
            if fallback_model != model:
                print(f"🔄 Trying fallback model: {fallback_model}")
                try:
                    response = client.chat.completions.create(
                        model=fallback_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=timeout
                    )
                    return response.choices[0].message.content.strip()
                except Exception as fallback_e:
                    print(f"❌ Fallback {fallback_model} also failed: {fallback_e}")
                    continue
        
        # If all models fail, raise the original exception
        raise e

def get_embedding(text: str, model: str = None, max_retries: int = 3) -> np.ndarray:
    """
    Generate embedding for the given text
    
    Args:
        text: Text to embed
        model: Embedding model name (defaults to config value)
        max_retries: Number of retry attempts
        
    Returns:
        np.ndarray: Embedding vector
        
    Raises:
        Exception: If embedding generation fails after retries
    """
    model = model or DOCUMENT_CONFIG['embedding']['model']
    
    # Truncate text if too long (embedding models have token limits)
    if len(text) > 8000:  # Rough character limit
        text = text[:8000] + "..."
    
    for attempt in range(max_retries):
        try:
            response = client.embeddings.create(
                model=model,
                input=text
            )
            embedding = response.data[0].embedding
            return np.array(embedding, dtype=np.float32)
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"⚠️ Embedding attempt {attempt + 1} failed: {e}")
                time.sleep(1)  # Brief pause before retry
            else:
                print(f"❌ Embedding generation failed after {max_retries} attempts: {e}")
                raise e

def get_embeddings_batch(texts: List[str], model: str = None, batch_size: int = None) -> np.ndarray:
    """
    Generate embeddings for multiple texts in batches
    
    Args:
        texts: List of texts to embed
        model: Embedding model name
        batch_size: Size of batches for processing
        
    Returns:
        np.ndarray: Array of embedding vectors
    """
    model = model or DOCUMENT_CONFIG['embedding']['model']
    batch_size = batch_size or DOCUMENT_CONFIG['embedding']['batch_size']
    
    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_texts = []
        
        # Truncate long texts in batch
        for text in batch:
            if len(text) > 8000:
                text = text[:8000] + "..."
            batch_texts.append(text)
        
        try:
            response = client.embeddings.create(
                model=model,
                input=batch_texts
            )
            
            batch_embeddings = [data.embedding for data in response.data]
            all_embeddings.extend(batch_embeddings)
            
            print(f"📊 Generated embeddings for batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
            
        except Exception as e:
            print(f"❌ Batch embedding failed for batch starting at {i}: {e}")
            # Generate embeddings individually for failed batch
            for text in batch_texts:
                try:
                    embedding = get_embedding(text, model)
                    all_embeddings.append(embedding.tolist())
                except:
                    # Use zero vector as fallback
                    dimension = 1536  # Default ada-002 dimension
                    all_embeddings.append([0.0] * dimension)
    
    return np.array(all_embeddings, dtype=np.float32)

def fixed_size_chunk(text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
    """
    Split text into fixed-size chunks with optional overlap
    
    Args:
        text: Text to chunk
        chunk_size: Size of each chunk in characters
        chunk_overlap: Overlap between consecutive chunks
        
    Returns:
        List[str]: List of text chunks
    """
    chunk_size = chunk_size or DOCUMENT_CONFIG['chunking']['chunk_size']
    chunk_overlap = chunk_overlap or DOCUMENT_CONFIG['chunking']['chunk_overlap']
    
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # If this isn't the last chunk, try to break at a word boundary
        if end < len(text):
            # Look for the last space within the chunk to avoid breaking words
            last_space = text.rfind(' ', start, end)
            if last_space != -1 and last_space > start:
                end = last_space
        
        chunk = text[start:end].strip()
        if chunk:  # Only add non-empty chunks
            chunks.append(chunk)
        
        # Move start position considering overlap
        start = max(end - chunk_overlap, start + 1)  # Ensure progress
        
        # Break if we've reached the end
        if start >= len(text):
            break
    
    return chunks

def semantic_chunk(text: str, max_chunk_size: int = None) -> List[str]:
    """
    Split text into semantic chunks based on paragraphs and sentences
    
    Args:
        text: Text to chunk
        max_chunk_size: Maximum size of each chunk
        
    Returns:
        List[str]: List of semantic chunks
    """
    max_chunk_size = max_chunk_size or DOCUMENT_CONFIG['chunking']['chunk_size']
    
    # Split by paragraphs first
    paragraphs = text.split('\n\n')
    chunks = []
    current_chunk = ""
    
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        
        # If paragraph alone is too big, split by sentences
        if len(paragraph) > max_chunk_size:
            sentences = re.split(r'[.!?]+', paragraph)
            
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                
                # If adding this sentence exceeds limit, save current chunk
                if current_chunk and len(current_chunk + " " + sentence) > max_chunk_size:
                    chunks.append(current_chunk)
                    current_chunk = sentence
                else:
                    current_chunk = current_chunk + " " + sentence if current_chunk else sentence
        
        # If adding this paragraph exceeds limit, save current chunk
        elif current_chunk and len(current_chunk + "\n\n" + paragraph) > max_chunk_size:
            chunks.append(current_chunk)
            current_chunk = paragraph
        else:
            current_chunk = current_chunk + "\n\n" + paragraph if current_chunk else paragraph
    
    # Add the last chunk
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks

def setup_document_index(documents: List[str], embedding_model: str = None) -> Dict[str, Any]:
    """
    Setup document index with embeddings and FAISS index
    
    Args:
        documents: List of document texts to index
        embedding_model: Model to use for embeddings
        
    Returns:
        Dict containing index data and metadata
    """
    print(f"📚 Setting up document index for {len(documents)} documents...")
    
    # Chunk documents
    all_chunks = []
    chunk_metadata = []
    
    for doc_idx, document in enumerate(documents):
        chunks = semantic_chunk(document, DOCUMENT_CONFIG['chunking']['chunk_size'])
        
        for chunk_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            chunk_metadata.append({
                'document_index': doc_idx,
                'chunk_index': chunk_idx,
                'chunk_length': len(chunk)
            })
    
    print(f"   Created {len(all_chunks)} chunks from {len(documents)} documents")
    
    # Generate embeddings
    embeddings = get_embeddings_batch(all_chunks, embedding_model)
    print(f"   Generated {len(embeddings)} embeddings")
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    
    # Choose index type based on size
    if len(embeddings) < 1000:
        index = faiss.IndexFlatL2(dimension)  # Exact search for small datasets
    else:
        # Use approximate search for larger datasets
        nlist = min(100, len(embeddings) // 10)  # Number of clusters
        index = faiss.IndexIVFFlat(faiss.IndexFlatL2(dimension), dimension, nlist)
        index.train(embeddings)
    
    index.add(embeddings)
    print(f"   Created FAISS index with {index.ntotal} vectors")
    
    return {
        'documents': all_chunks,
        'embeddings': embeddings,
        'index': index,
        'metadata': chunk_metadata,
        'original_documents': documents,
        'index_type': type(index).__name__,
        'dimension': dimension,
        'created_at': time.time()
    }

def calculate_response_quality(query: str, response: str, retrieval_result = None, 
                             query_features = None) -> float:
    """
    Calculate quality score for a generated response
    
    Args:
        query: Original query
        response: Generated response
        retrieval_result: Result from RAG retrieval
        query_features: Features extracted from query
        
    Returns:
        float: Quality score between 0 and 1
    """
    quality_factors = []
    weights = QUALITY_CONFIG['factors']
    
    # 1. Completeness assessment
    completeness_score = assess_completeness(query, response, query_features)
    quality_factors.append(('completeness', completeness_score, weights['completeness_weight']))
    
    # 2. Relevance assessment
    relevance_score = assess_relevance(query, response, retrieval_result)
    quality_factors.append(('relevance', relevance_score, weights['relevance_weight']))
    
    # 3. Accuracy assessment (basic heuristics)
    accuracy_score = assess_accuracy(response, retrieval_result)
    quality_factors.append(('accuracy', accuracy_score, weights['accuracy_weight']))
    
    # Calculate weighted average
    total_score = sum(score * weight for _, score, weight in quality_factors)
    total_weight = sum(weight for _, _, weight in quality_factors)
    
    final_score = total_score / total_weight if total_weight > 0 else 0.0
    
    return min(max(final_score, 0.0), 1.0)  # Clamp to [0, 1]

def assess_completeness(query: str, response: str, query_features = None) -> float:
    """Assess how completely the response addresses the query"""
    completeness_indicators = []
    
    # Length-based heuristic
    if len(response) < 50:
        completeness_indicators.append(0.2)  # Very short responses are likely incomplete
    elif len(response) < 200:
        completeness_indicators.append(0.6)  # Short but potentially complete
    else:
        completeness_indicators.append(0.9)   # Longer responses more likely complete
    
    # Query-specific completeness
    if query_features:
        # Multi-part queries should have comprehensive responses
        if query_features.has_conjunctions and len(response) > 300:
            completeness_indicators.append(0.9)
        elif query_features.has_conjunctions and len(response) < 200:
            completeness_indicators.append(0.4)
        
        # Comparative queries should address both sides
        if query_features.has_comparatives:
            compare_words = ['compared to', 'versus', 'while', 'whereas', 'however', 'but']
            if any(word in response.lower() for word in compare_words):
                completeness_indicators.append(0.8)
            else:
                completeness_indicators.append(0.5)
    
    # Check if response acknowledges inability to answer
    uncertainty_phrases = ['cannot answer', 'not sure', 'unclear', 'insufficient information']
    if any(phrase in response.lower() for phrase in uncertainty_phrases):
        completeness_indicators.append(0.3)
    
    return sum(completeness_indicators) / len(completeness_indicators) if completeness_indicators else 0.5

def assess_relevance(query: str, response: str, retrieval_result = None) -> float:
    """Assess how relevant the response is to the query"""
    relevance_indicators = []
    
    # Basic keyword overlap
    query_words = set(re.findall(r'\b\w+\b', query.lower()))
    response_words = set(re.findall(r'\b\w+\b', response.lower()))
    
    # Remove common stop words
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'}
    query_words = query_words - stop_words
    response_words = response_words - stop_words
    
    if query_words:
        keyword_overlap = len(query_words.intersection(response_words)) / len(query_words)
        relevance_indicators.append(keyword_overlap)
    
    # Use retrieval confidence as relevance indicator
    if retrieval_result and hasattr(retrieval_result, 'confidence'):
        relevance_indicators.append(retrieval_result.confidence)
    
    # Check for direct question answering patterns
    if query.lower().startswith(('what', 'how', 'why', 'when', 'where', 'who')):
        # Response should not just repeat the question
        if query.lower() not in response.lower():
            relevance_indicators.append(0.8)
        else:
            relevance_indicators.append(0.4)
    
    return sum(relevance_indicators) / len(relevance_indicators) if relevance_indicators else 0.5

def assess_accuracy(response: str, retrieval_result = None) -> float:
    """Assess basic accuracy indicators in the response"""
    accuracy_indicators = []
    
    # Check for contradictory statements (basic heuristic)
    contradiction_patterns = [
        (r'\bnot\b.*\bis\b', r'\bis\b'),
        (r'\bno\b.*\byes\b', r'\byes\b.*\bno\b'),
        (r'\balways\b.*\bnever\b', r'\bnever\b.*\balways\b')
    ]
    
    has_contradictions = False
    for pattern1, pattern2 in contradiction_patterns:
        if re.search(pattern1, response, re.IGNORECASE) and re.search(pattern2, response, re.IGNORECASE):
            has_contradictions = True
            break
    
    if not has_contradictions:
        accuracy_indicators.append(0.8)
    else:
        accuracy_indicators.append(0.3)
    
    # Check for hedge words that might indicate uncertainty
    hedge_words = ['might', 'could', 'possibly', 'perhaps', 'may be', 'seems like']
    hedge_count = sum(1 for word in hedge_words if word in response.lower())
    
    if hedge_count == 0:
        accuracy_indicators.append(0.9)  # Confident response
    elif hedge_count <= 2:
        accuracy_indicators.append(0.7)  # Some uncertainty is fine
    else:
        accuracy_indicators.append(0.5)  # Too much uncertainty
    
    # Use retrieval quality as accuracy proxy
    if retrieval_result and len(retrieval_result.documents) > 0:
        avg_score = sum(retrieval_result.scores) / len(retrieval_result.scores)
        accuracy_indicators.append(avg_score)
    
    return sum(accuracy_indicators) / len(accuracy_indicators) if accuracy_indicators else 0.5

def calculate_text_similarity(text1: str, text2: str) -> float:
    """Calculate similarity between two texts using simple overlap"""
    words1 = set(re.findall(r'\b\w+\b', text1.lower()))
    words2 = set(re.findall(r'\b\w+\b', text2.lower()))
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union) if union else 0.0

def extract_key_phrases(text: str, max_phrases: int = 10) -> List[str]:
    """Extract key phrases from text using simple heuristics"""
    # Split into sentences
    sentences = re.split(r'[.!?]+', text)
    
    # Extract noun phrases and important terms
    key_phrases = []
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        # Look for capitalized terms (likely proper nouns/technical terms)
        capitalized = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', sentence)
        key_phrases.extend(capitalized)
        
        # Look for quoted terms
        quoted = re.findall(r'"([^"]+)"', sentence)
        key_phrases.extend(quoted)
        
        # Look for technical terms (words with numbers/hyphens)
        technical = re.findall(r'\b\w*\d+\w*\b|\b\w+-\w+\b', sentence)
        key_phrases.extend(technical)
    
    # Remove duplicates and limit
    unique_phrases = list(set(key_phrases))
    return unique_phrases[:max_phrases]

def format_retrieval_results(retrieval_result, max_docs: int = 5) -> str:
    """Format retrieval results for display"""
    if not retrieval_result or not retrieval_result.documents:
        return "No documents retrieved."
    
    formatted = [f"📊 Retrieved {len(retrieval_result.documents)} documents using {retrieval_result.strategy_used}"]
    formatted.append(f"🎯 Confidence: {retrieval_result.confidence:.3f}")
    formatted.append("")
    
    for i, (doc, score) in enumerate(zip(retrieval_result.documents[:max_docs], retrieval_result.scores[:max_docs])):
        formatted.append(f"📄 Document {i+1} (score: {score:.3f})")
        formatted.append(f"   {doc[:200]}...")
        formatted.append("")
    
    if len(retrieval_result.documents) > max_docs:
        formatted.append(f"... and {len(retrieval_result.documents) - max_docs} more documents")
    
    return "\n".join(formatted)

def save_session_data(session_data: Dict[str, Any], filepath: str):
    """Save session data to file for analysis"""
    import json
    
    # Convert numpy arrays to lists for JSON serialization
    def convert_for_json(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(item) for item in obj]
        else:
            return obj
    
    json_data = convert_for_json(session_data)
    
    try:
        with open(filepath, 'w') as f:
            json.dump(json_data, f, indent=2, default=str)
        print(f"💾 Session data saved to {filepath}")
    except Exception as e:
        print(f"❌ Failed to save session data: {e}")

def load_session_data(filepath: str) -> Dict[str, Any]:
    """Load session data from file"""
    import json
    
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"📄 No session data found at {filepath}")
        return {}
    except Exception as e:
        print(f"❌ Failed to load session data: {e}")
        return {}

# Testing functions
def test_embeddings():
    """Test embedding generation"""
    print("🧪 Testing Embedding Functions")
    print("=" * 40)
    
    test_texts = [
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning uses neural networks with multiple layers.",
        "Python is a popular programming language."
    ]
    
    # Test single embedding
    print("Testing single embedding...")
    embedding = get_embedding(test_texts[0])
    print(f"✅ Single embedding shape: {embedding.shape}")
    
    # Test batch embeddings
    print("Testing batch embeddings...")
    batch_embeddings = get_embeddings_batch(test_texts)
    print(f"✅ Batch embeddings shape: {batch_embeddings.shape}")
    
    # Test similarity
    similarity = np.dot(batch_embeddings[0], batch_embeddings[1])
    print(f"✅ Similarity between first two texts: {similarity:.3f}")

def test_chunking():
    """Test text chunking functions"""
    print("🧪 Testing Chunking Functions")
    print("=" * 40)
    
    test_text = """
    Machine learning is a method of data analysis that automates analytical model building. 
    It is a branch of artificial intelligence based on the idea that systems can learn from data, 
    identify patterns and make decisions with minimal human intervention.
    
    Deep learning is part of a broader family of machine learning methods based on artificial neural networks. 
    Learning can be supervised, semi-supervised or unsupervised. Deep learning architectures such as deep neural networks, 
    deep belief networks, recurrent neural networks and convolutional neural networks have been applied to fields 
    including computer vision, natural language processing, and speech recognition.
    """
    
    # Test fixed-size chunking
    fixed_chunks = fixed_size_chunk(test_text, chunk_size=200, chunk_overlap=50)
    print(f"✅ Fixed chunks: {len(fixed_chunks)}")
    for i, chunk in enumerate(fixed_chunks):
        print(f"   Chunk {i+1}: {len(chunk)} chars - {chunk[:50]}...")
    
    # Test semantic chunking
    semantic_chunks = semantic_chunk(test_text, max_chunk_size=300)
    print(f"✅ Semantic chunks: {len(semantic_chunks)}")
    for i, chunk in enumerate(semantic_chunks):
        print(f"   Chunk {i+1}: {len(chunk)} chars - {chunk[:50]}...")

def test_quality_assessment():
    """Test quality assessment functions"""
    print("🧪 Testing Quality Assessment")
    print("=" * 40)
    
    test_cases = [
        {
            "query": "What is machine learning?",
            "response": "Machine learning is a method of data analysis that automates analytical model building using algorithms that learn from data.",
            "expected_quality": "good"
        },
        {
            "query": "Compare supervised and unsupervised learning",
            "response": "Supervised learning uses labeled data while unsupervised learning finds patterns in unlabeled data.",
            "expected_quality": "acceptable"
        },
        {
            "query": "How does deep learning work?",
            "response": "Yes.",
            "expected_quality": "poor"
        }
    ]
    
    for i, test_case in enumerate(test_cases):
        quality_score = calculate_response_quality(
            test_case["query"], 
            test_case["response"]
        )
        
        print(f"Test {i+1}:")
        print(f"  Query: {test_case['query']}")
        print(f"  Response: {test_case['response'][:50]}...")
        print(f"  Quality Score: {quality_score:.3f}")
        print(f"  Expected: {test_case['expected_quality']}")
        print()

if __name__ == "__main__":
    print("🔧 Testing Utility Functions")
    print("=" * 50)
    
    try:
        test_chunking()
        print()
        test_quality_assessment()
        print()
        # Only test embeddings if API key is available
        if os.environ.get("OPENAI_API_KEY", "").startswith("sk-"):
            test_embeddings()
        else:
            print("⚠️ Skipping embedding tests (no API key found)")
            
    except Exception as e:
        print(f"❌ Test error: {e}")
    
    print("\n✅ Utility testing complete!")