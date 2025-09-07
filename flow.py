"""
PocketFlow Flow Definitions for Intelligent RAG Agent

This module defines the main RAG agent flow that orchestrates the entire
intelligent retrieval-augmented generation process.
"""

from pocketflow import Flow
from nodes import (
    QueryAnalysisNode, 
    StrategySelectionNode, 
    DocumentIndexingNode,
    RAGExecutionNode, 
    ResponseGenerationNode,
    QualityAssessmentNode,
    PerformanceTrackingNode
)

def create_initialization_flow():
    """
    Create flow for one-time initialization (document indexing)
    
    Returns:
        Flow: Initialization flow for setting up document indices
    """
    # Create initialization nodes
    index_node = DocumentIndexingNode()
    
    # Simple flow with just document indexing
    init_flow = Flow(start=index_node)
    
    print("🏗️ Initialization flow created")
    return init_flow

def create_rag_agent_flow():
    """
    Create the main RAG agent flow that processes queries intelligently
    
    The flow orchestrates:
    1. Query Analysis - Extract features and characteristics
    2. Strategy Selection - Choose optimal RAG strategy
    3. RAG Execution - Execute selected strategy with fallbacks
    4. Response Generation - Generate final response using retrieved context
    5. Quality Assessment - Evaluate response quality
    6. Performance Tracking - Record metrics for improvement
    
    Returns:
        Flow: Complete RAG agent flow
    """
    
    # Create nodes
    query_analysis_node = QueryAnalysisNode()
    strategy_selection_node = StrategySelectionNode()
    rag_execution_node = RAGExecutionNode()
    response_generation_node = ResponseGenerationNode()
    quality_assessment_node = QualityAssessmentNode()
    performance_tracking_node = PerformanceTrackingNode()
    
    # Connect the main flow
    query_analysis_node >> strategy_selection_node >> rag_execution_node
    
    # Handle different RAG execution outcomes
    rag_execution_node >> response_generation_node  # default path (good quality)
    rag_execution_node - "acceptable" >> response_generation_node  # acceptable quality
    rag_execution_node - "low_quality" >> strategy_selection_node  # retry with different strategy
    
    # Continue with response generation outcomes
    response_generation_node >> quality_assessment_node
    
    # Handle quality assessment outcomes
    quality_assessment_node >> performance_tracking_node  # default path (good quality)
    quality_assessment_node - "acceptable" >> performance_tracking_node  # acceptable quality
    quality_assessment_node - "retry" >> rag_execution_node  # retry execution with fallback
    
    # Create the main flow
    main_flow = Flow(start=query_analysis_node)
    
    print("🤖 Main RAG agent flow created")
    return main_flow

def create_conversation_flow():
    """
    Create flow for handling multi-turn conversations
    
    This flow maintains conversation context and adapts strategy selection
    based on conversation history.
    
    Returns:
        Flow: Conversation-aware RAG flow
    """
    
    # Create conversation-aware nodes (same as main flow but with context handling)
    query_analysis_node = QueryAnalysisNode()
    strategy_selection_node = StrategySelectionNode()
    rag_execution_node = RAGExecutionNode()
    response_generation_node = ResponseGenerationNode()
    quality_assessment_node = QualityAssessmentNode()
    performance_tracking_node = PerformanceTrackingNode()
    
    # Connect nodes with conversation context
    query_analysis_node >> strategy_selection_node >> rag_execution_node
    rag_execution_node >> response_generation_node
    response_generation_node >> quality_assessment_node >> performance_tracking_node
    
    # Add retry mechanisms for conversation flow
    quality_assessment_node - "retry" >> strategy_selection_node
    rag_execution_node - "low_quality" >> strategy_selection_node
    
    conversation_flow = Flow(start=query_analysis_node)
    
    print("💬 Conversation RAG flow created")
    return conversation_flow

def create_batch_processing_flow():
    """
    Create flow for processing multiple queries in batch
    
    Returns:
        Flow: Batch processing flow
    """
    from pocketflow import BatchFlow
    
    # Create batch-aware nodes
    query_analysis_node = QueryAnalysisNode()
    strategy_selection_node = StrategySelectionNode() 
    rag_execution_node = RAGExecutionNode()
    response_generation_node = ResponseGenerationNode()
    quality_assessment_node = QualityAssessmentNode()
    performance_tracking_node = PerformanceTrackingNode()
    
    # Connect nodes
    query_analysis_node >> strategy_selection_node >> rag_execution_node
    rag_execution_node >> response_generation_node >> quality_assessment_node
    quality_assessment_node >> performance_tracking_node
    
    # Create batch flow
    batch_flow = BatchFlow(start=query_analysis_node)
    
    print("📦 Batch processing flow created")
    return batch_flow

# Pre-defined flow instances
initialization_flow = create_initialization_flow()
rag_agent_flow = create_rag_agent_flow()
conversation_flow = create_conversation_flow()
batch_flow = create_batch_processing_flow()

def run_complete_rag_session(query: str, documents=None, conversation_history=None):
    """
    Run a complete RAG session with initialization and query processing
    
    Args:
        query: The user query to process
        documents: Optional custom documents (uses sample docs if None)
        conversation_history: Optional conversation context
        
    Returns:
        dict: Complete session results including response and metrics
    """
    import time
    from config import SAMPLE_DOCUMENTS
    
    print("🚀 Starting complete RAG session")
    print("=" * 60)
    
    # Prepare shared state
    shared = {
        "query": query,
        "conversation_history": conversation_history or [],
        "session_start_time": time.time(),
        "session_id": f"session_{int(time.time())}"
    }
    
    # Add documents if provided
    if documents:
        shared["documents"] = documents
    
    # Step 1: Initialize document index (if not already done)
    if "document_index" not in shared:
        print("\n📚 Phase 1: Document Indexing")
        print("-" * 30)
        initialization_flow.run(shared)
    
    # Step 2: Process the query
    print("\n🤖 Phase 2: Query Processing")
    print("-" * 30)
    
    # Choose flow based on context
    if conversation_history:
        flow_to_use = conversation_flow
        print("💬 Using conversation flow")
    else:
        flow_to_use = rag_agent_flow  
        print("🤖 Using standard RAG flow")
    
    # Run the main flow
    flow_to_use.run(shared)
    
    # Prepare results
    results = {
        "query": query,
        "response": shared.get("response", "No response generated"),
        "strategy_used": shared.get("strategy_selection", {}).primary_strategy.value if shared.get("strategy_selection") else "unknown",
        "strategy_confidence": shared.get("strategy_confidence", 0.0),
        "quality_score": shared.get("quality_score", 0.0),
        "quality_assessment": shared.get("quality_assessment", {}),
        "retrieval_confidence": shared.get("retrieval_confidence", 0.0),
        "documents_retrieved": len(shared.get("retrieved_documents", [])),
        "performance_metrics": shared.get("performance_metrics", {}),
        "execution_time": time.time() - shared.get("session_start_time", time.time())
    }
    
    print("\n✅ RAG session complete!")
    print(f"Strategy: {results['strategy_used']}")
    print(f"Quality: {results['quality_score']:.3f}")
    print(f"Time: {results['execution_time']:.2f}s")
    print(f"Response length: {len(results['response'])} characters")
    
    return results

def run_batch_queries(queries, documents=None):
    """
    Process multiple queries in batch
    
    Args:
        queries: List of query strings
        documents: Optional custom documents
        
    Returns:
        list: Results for each query
    """
    print(f"📦 Starting batch processing of {len(queries)} queries")
    print("=" * 60)
    
    # Initialize once for all queries
    shared = {
        "session_start_time": time.time(),
        "batch_mode": True
    }
    
    if documents:
        shared["documents"] = documents
    
    # Initialize document index
    initialization_flow.run(shared)
    
    # Process each query
    results = []
    for i, query in enumerate(queries):
        print(f"\n📝 Processing query {i+1}/{len(queries)}: {query[:50]}...")
        
        query_shared = shared.copy()
        query_shared.update({
            "query": query,
            "query_index": i,
            "session_start_time": time.time()
        })
        
        try:
            rag_agent_flow.run(query_shared)
            
            result = {
                "query": query,
                "response": query_shared.get("response", "No response generated"),
                "strategy_used": query_shared.get("strategy_selection", {}).primary_strategy.value if query_shared.get("strategy_selection") else "unknown",
                "quality_score": query_shared.get("quality_score", 0.0),
                "execution_time": time.time() - query_shared.get("session_start_time", time.time())
            }
            results.append(result)
            
        except Exception as e:
            print(f"❌ Error processing query {i+1}: {e}")
            results.append({
                "query": query,
                "response": f"Error: {str(e)}",
                "strategy_used": "error",
                "quality_score": 0.0,
                "execution_time": 0.0
            })
    
    print(f"\n✅ Batch processing complete!")
    print(f"Processed: {len(results)}/{len(queries)} queries")
    
    return results

# Testing function
def test_flows():
    """Test all flow configurations"""
    print("🧪 Testing RAG Agent Flows")
    print("=" * 50)
    
    test_queries = [
        "What is machine learning?",
        "Compare transformers and RNNs for NLP tasks",
        "How can I implement a neural network from scratch?"
    ]
    
    # Test single query processing
    print("\n🔍 Testing single query processing...")
    for query in test_queries[:1]:  # Test one query
        try:
            result = run_complete_rag_session(query)
            print(f"✅ Success: {result['strategy_used']} strategy, quality: {result['quality_score']:.3f}")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # Test conversation flow
    print("\n💬 Testing conversation flow...")
    try:
        history = ["What is deep learning?", "Deep learning is a subset of machine learning..."]
        result = run_complete_rag_session("How does it differ from traditional ML?", conversation_history=history)
        print(f"✅ Conversation success: {result['strategy_used']} strategy")
    except Exception as e:
        print(f"❌ Conversation error: {e}")
    
    # Test batch processing
    print("\n📦 Testing batch processing...")
    try:
        results = run_batch_queries(test_queries[:2])  # Test 2 queries
        print(f"✅ Batch success: {len(results)} queries processed")
    except Exception as e:
        print(f"❌ Batch error: {e}")

if __name__ == "__main__":
    test_flows()