"""
PocketFlow Nodes for Intelligent RAG Agent

This module defines PocketFlow nodes that implement the RAG agent workflow:
1. QueryAnalysisNode - Analyzes incoming queries
2. StrategySelectionNode - Selects optimal RAG strategy
3. RAGExecutionNode - Executes the selected strategy
4. QualityAssessmentNode - Evaluates response quality
5. ResponseGenerationNode - Generates final response
6. PerformanceTrackingNode - Records performance metrics
"""

import time
import numpy as np
from pocketflow import Node, Flow
from typing import Dict, Any, List, Optional
from dataclasses import asdict

from query_analyzer import QueryAnalyzer, QueryFeatures
from strategy_selector import StrategySelector, StrategySelection, StrategyType
from rag_strategies import get_strategy, RetrievalResult
from config import QUALITY_CONFIG, LLM_CONFIG, SAMPLE_DOCUMENTS
from utils import call_llm, calculate_response_quality, setup_document_index

class QueryAnalysisNode(Node):
    """Node that analyzes incoming queries to extract features"""
    
    def __init__(self):
        super().__init__()
        self.analyzer = QueryAnalyzer()
        print("🔍 QueryAnalysisNode initialized")
    
    def prep(self, shared: Dict[str, Any]) -> str:
        """Extract query from shared state"""
        return shared.get("query", "")
    
    def exec(self, query: str) -> QueryFeatures:
        """Analyze the query and extract features"""
        print(f"🔍 Analyzing query: {query[:100]}...")
        
        # Analyze query (context history will be handled in prep if needed)
        features = self.analyzer.analyze_query(query)
        
        print(f"   Complexity: {features.complexity_score:.3f}")
        print(f"   Type: {features.query_type}")
        print(f"   Entities: {features.entities[:3]}...")  # Show first 3
        print(f"   Technical domains: {features.technical_domains}")
        print(f"   Intent: {features.intent}")
        print(f"   Confidence: {features.confidence:.3f}")
        
        return features
    
    def post(self, shared: Dict[str, Any], prep_res: str, exec_res: QueryFeatures) -> str:
        """Store query features in shared state"""
        shared["query_features"] = exec_res
        shared["analysis_metadata"] = {
            "analyzed_at": time.time(),
            "analyzer_confidence": exec_res.confidence
        }
        
        print(f"✅ Query analysis complete")
        return "default"

class StrategySelectionNode(Node):
    """Node that selects the optimal RAG strategy"""
    
    def __init__(self):
        super().__init__()
        self.selector = StrategySelector()
        print("🎯 StrategySelectionNode initialized")
    
    def prep(self, shared: Dict[str, Any]) -> tuple:
        """Get query features and context from shared state"""
        query_features = shared.get("query_features")
        context = {
            "history": shared.get("conversation_history", []),
            "previous_strategies": shared.get("previous_strategies", []),
            "time_constraint": shared.get("time_constraint", None)
        }
        return query_features, context
    
    def exec(self, inputs: tuple) -> StrategySelection:
        """Select the optimal strategy"""
        query_features, context = inputs
        
        print(f"🎯 Selecting optimal RAG strategy...")
        
        # Select strategy
        selection = self.selector.select_strategy(query_features, context)
        
        print(f"   Primary: {selection.primary_strategy.value}")
        print(f"   Confidence: {selection.confidence:.3f}")
        print(f"   Fallbacks: {[s.value for s in selection.fallback_strategies[:2]]}")
        
        return selection
    
    def post(self, shared: Dict[str, Any], prep_res: tuple, exec_res: StrategySelection) -> str:
        """Store strategy selection in shared state"""
        shared["strategy_selection"] = exec_res
        shared["selected_strategy"] = exec_res.primary_strategy
        shared["strategy_confidence"] = exec_res.confidence
        
        # Track strategy usage
        if "previous_strategies" not in shared:
            shared["previous_strategies"] = []
        shared["previous_strategies"].append(exec_res.primary_strategy.value)
        
        print(f"✅ Strategy selection complete: {exec_res.primary_strategy.value}")
        return "default"

class DocumentIndexingNode(Node):
    """Node that sets up document indexing (run once during initialization)"""
    
    def __init__(self):
        super().__init__()
        print("📚 DocumentIndexingNode initialized")
    
    def prep(self, shared: Dict[str, Any]) -> List[str]:
        """Get documents to index"""
        # Use sample documents or custom documents
        if "documents" in shared:
            return shared["documents"]
        else:
            return [doc["content"] for doc in SAMPLE_DOCUMENTS]
    
    def exec(self, documents: List[str]) -> Dict[str, Any]:
        """Create document index"""
        print(f"📚 Indexing {len(documents)} documents...")
        
        index_data = setup_document_index(documents)
        
        print(f"✅ Document indexing complete")
        return index_data
    
    def post(self, shared: Dict[str, Any], prep_res: List[str], exec_res: Dict[str, Any]) -> str:
        """Store index data in shared state"""
        shared["document_index"] = exec_res
        shared["documents"] = prep_res
        print(f"✅ Document index ready with {len(prep_res)} documents")
        return "default"

class RAGExecutionNode(Node):
    """Node that executes the selected RAG strategy"""
    
    def __init__(self):
        super().__init__(max_retries=2)  # Allow retries for failed retrievals
        self._strategy_cache = {}
        print("🚀 RAGExecutionNode initialized")
    
    def prep(self, shared: Dict[str, Any]) -> tuple:
        """Get strategy selection, query features, and document index"""
        strategy_selection = shared.get("strategy_selection")
        query_features = shared.get("query_features")
        query = shared.get("query")
        document_index = shared.get("document_index")
        context = {
            "history": shared.get("conversation_history", []),
            "session_id": shared.get("session_id", "default")
        }
        
        return strategy_selection, query_features, query, document_index, context
    
    def exec(self, inputs: tuple) -> RetrievalResult:
        """Execute the RAG strategy"""
        strategy_selection, query_features, query, document_index, context = inputs
        
        strategy_type = strategy_selection.primary_strategy
        print(f"🚀 Executing {strategy_type.value} strategy...")
        
        start_time = time.time()
        
        # Get strategy instance (with caching)
        strategy = self._get_strategy_instance(strategy_type, document_index)
        
        # Execute retrieval
        result = strategy.retrieve(query, query_features, context)
        
        execution_time = time.time() - start_time
        result.metadata["execution_time"] = execution_time
        
        print(f"✅ Retrieved {len(result.documents)} documents in {execution_time:.2f}s")
        print(f"   Confidence: {result.confidence:.3f}")
        
        return result
    
    def exec_fallback(self, inputs: tuple, exc: Exception) -> RetrievalResult:
        """Fallback execution with alternative strategy"""
        strategy_selection, query_features, query, document_index, context = inputs
        
        print(f"⚠️ Primary strategy failed: {exc}")
        print(f"🔄 Trying fallback strategy...")
        
        # Try first fallback strategy
        if strategy_selection.fallback_strategies:
            fallback_strategy = strategy_selection.fallback_strategies[0]
            print(f"🚀 Executing fallback: {fallback_strategy.value}")
            
            try:
                strategy = self._get_strategy_instance(fallback_strategy, document_index)
                result = strategy.retrieve(query, query_features, context)
                result.metadata["used_fallback"] = True
                result.metadata["original_strategy"] = strategy_selection.primary_strategy.value
                
                print(f"✅ Fallback successful: {len(result.documents)} documents retrieved")
                return result
            
            except Exception as fallback_exc:
                print(f"❌ Fallback also failed: {fallback_exc}")
        
        # Last resort: simple retrieval
        print(f"🔄 Using simple retrieval as last resort...")
        try:
            simple_strategy = self._get_strategy_instance(StrategyType.SIMPLE_RETRIEVAL, document_index)
            result = simple_strategy.retrieve(query, query_features, context)
            result.metadata["used_last_resort"] = True
            return result
        except:
            # Return empty result if everything fails
            return RetrievalResult(
                documents=[],
                scores=[],
                metadata={"total_failure": True},
                strategy_used="none",
                confidence=0.0
            )
    
    def _get_strategy_instance(self, strategy_type: StrategyType, document_index: Dict[str, Any]):
        """Get strategy instance with caching"""
        strategy_name = strategy_type.value
        
        if strategy_name not in self._strategy_cache:
            strategy = get_strategy(strategy_name)
            # Setup strategy with document index
            if document_index:
                strategy.setup_index(
                    document_index["documents"], 
                    document_index.get("embeddings")
                )
            self._strategy_cache[strategy_name] = strategy
        
        return self._strategy_cache[strategy_name]
    
    def post(self, shared: Dict[str, Any], prep_res: tuple, exec_res: RetrievalResult) -> str:
        """Store retrieval results in shared state"""
        shared["retrieval_result"] = exec_res
        shared["retrieved_documents"] = exec_res.documents
        shared["retrieval_confidence"] = exec_res.confidence
        shared["execution_metadata"] = exec_res.metadata
        
        print(f"✅ RAG execution complete")
        
        # Return action based on quality
        if exec_res.confidence >= QUALITY_CONFIG["thresholds"]["good_quality"]:
            return "default"
        elif exec_res.confidence >= QUALITY_CONFIG["thresholds"]["minimum_acceptable"]:
            return "acceptable"
        else:
            return "low_quality"

class ResponseGenerationNode(Node):
    """Node that generates the final response using retrieved context"""
    
    def __init__(self):
        super().__init__(max_retries=2)
        print("📝 ResponseGenerationNode initialized")
    
    def prep(self, shared: Dict[str, Any]) -> tuple:
        """Get query and retrieval results"""
        query = shared.get("query", "")
        retrieval_result = shared.get("retrieval_result")
        query_features = shared.get("query_features")
        
        return query, retrieval_result, query_features
    
    def exec(self, inputs: tuple) -> str:
        """Generate response using LLM"""
        query, retrieval_result, query_features = inputs
        
        print(f"📝 Generating response for query...")
        
        if not retrieval_result.documents:
            return self._generate_no_context_response(query)
        
        # Create context from retrieved documents
        context = self._create_context(retrieval_result.documents, retrieval_result.scores)
        
        # Generate response based on query type and intent
        response = self._generate_contextual_response(query, context, query_features, retrieval_result)
        
        print(f"✅ Response generated ({len(response)} characters)")
        return response
    
    def _create_context(self, documents: List[str], scores: List[float]) -> str:
        """Create structured context from retrieved documents"""
        context_parts = []
        
        for i, (doc, score) in enumerate(zip(documents, scores)):
            # Truncate long documents
            truncated_doc = doc[:800] + "..." if len(doc) > 800 else doc
            context_parts.append(f"[Source {i+1} (relevance: {score:.2f})]: {truncated_doc}")
        
        return "\n\n".join(context_parts)
    
    def _generate_contextual_response(self, query: str, context: str, 
                                    query_features: QueryFeatures, 
                                    retrieval_result: RetrievalResult) -> str:
        """Generate response based on query type and context"""
        
        # Customize prompt based on query type and intent
        if query_features.query_type == "comparative":
            prompt_template = """You are an AI assistant providing detailed comparative analysis. Based on the retrieved context, provide a comprehensive comparison that addresses the query.

Query: {query}

Context:
{context}

Please provide a detailed comparative analysis that:
1. Highlights key similarities and differences
2. Provides specific examples from the context
3. Offers balanced insights
4. Concludes with practical implications

Response:"""
        
        elif query_features.query_type == "analytical":
            prompt_template = """You are an AI assistant providing in-depth analytical responses. Based on the retrieved context, provide a thorough analysis.

Query: {query}

Context:
{context}

Please provide a comprehensive analysis that:
1. Examines multiple dimensions of the topic
2. Uses specific evidence from the context
3. Identifies patterns and relationships
4. Discusses implications and applications

Response:"""
        
        elif query_features.intent == "educational":
            prompt_template = """You are an educational AI assistant. Explain the topic clearly and comprehensively based on the provided context.

Query: {query}

Context:
{context}

Please provide an educational response that:
1. Explains concepts clearly and step-by-step
2. Uses examples from the context
3. Defines technical terms when needed
4. Provides practical applications or relevance

Response:"""
        
        else:
            # General response template
            prompt_template = """Based on the provided context, answer the following query accurately and comprehensively.

Query: {query}

Context:
{context}

Please provide a clear, accurate, and helpful response that directly addresses the query using the provided context. Be specific and cite relevant information from the sources.

Response:"""
        
        # Format prompt
        prompt = prompt_template.format(query=query, context=context)
        
        # Generate response
        try:
            response = call_llm(prompt)
            
            # Add metadata about sources used
            if len(retrieval_result.documents) > 1:
                response += f"\n\n[This response synthesized information from {len(retrieval_result.documents)} sources using {retrieval_result.strategy_used} strategy]"
            
            return response
            
        except Exception as e:
            print(f"❌ LLM generation failed: {e}")
            return f"I apologize, but I encountered an error while generating the response. However, I was able to retrieve relevant information: {context[:500]}..."
    
    def _generate_no_context_response(self, query: str) -> str:
        """Generate response when no relevant context is retrieved"""
        prompt = f"""The user asked: {query}

No specific context was retrieved for this query. Please provide a helpful general response based on your knowledge, but acknowledge the limitations.

Response:"""
        
        try:
            response = call_llm(prompt)
            response += "\n\n[Note: This response is based on general knowledge as no specific context was retrieved.]"
            return response
        except:
            return "I apologize, but I'm unable to provide a response to this query at the moment. Please try rephrasing your question or ask something else."
    
    def post(self, shared: Dict[str, Any], prep_res: tuple, exec_res: str) -> str:
        """Store generated response"""
        shared["response"] = exec_res
        shared["response_generated_at"] = time.time()
        
        print(f"✅ Response generation complete")
        return "default"

class QualityAssessmentNode(Node):
    """Node that assesses the quality of the generated response"""
    
    def __init__(self):
        super().__init__()
        print("⭐ QualityAssessmentNode initialized")
    
    def prep(self, shared: Dict[str, Any]) -> tuple:
        """Get query, response, and retrieval data for quality assessment"""
        query = shared.get("query", "")
        response = shared.get("response", "")
        retrieval_result = shared.get("retrieval_result")
        query_features = shared.get("query_features")
        
        return query, response, retrieval_result, query_features
    
    def exec(self, inputs: tuple) -> Dict[str, Any]:
        """Assess response quality"""
        query, response, retrieval_result, query_features = inputs
        
        print(f"⭐ Assessing response quality...")
        
        # Calculate quality metrics
        quality_score = calculate_response_quality(query, response, retrieval_result, query_features)
        
        # Determine overall assessment
        thresholds = QUALITY_CONFIG["thresholds"]
        if quality_score >= thresholds["excellent_quality"]:
            assessment = "excellent"
        elif quality_score >= thresholds["good_quality"]:
            assessment = "good"
        elif quality_score >= thresholds["minimum_acceptable"]:
            assessment = "acceptable"
        else:
            assessment = "poor"
        
        quality_data = {
            "overall_score": quality_score,
            "assessment": assessment,
            "retrieval_confidence": retrieval_result.confidence if retrieval_result else 0.0,
            "response_length": len(response),
            "context_used": len(retrieval_result.documents) if retrieval_result else 0,
            "assessed_at": time.time()
        }
        
        print(f"   Quality score: {quality_score:.3f} ({assessment})")
        return quality_data
    
    def post(self, shared: Dict[str, Any], prep_res: tuple, exec_res: Dict[str, Any]) -> str:
        """Store quality assessment and determine next action"""
        shared["quality_assessment"] = exec_res
        shared["quality_score"] = exec_res["overall_score"]
        
        print(f"✅ Quality assessment complete: {exec_res['assessment']}")
        
        # Return action based on quality
        assessment = exec_res["assessment"]
        if assessment in ["excellent", "good"]:
            return "default"
        elif assessment == "acceptable":
            return "acceptable"
        else:
            return "retry"

class PerformanceTrackingNode(Node):
    """Node that tracks performance metrics for continuous improvement"""
    
    def __init__(self):
        super().__init__()
        print("📊 PerformanceTrackingNode initialized")
    
    def prep(self, shared: Dict[str, Any]) -> Dict[str, Any]:
        """Gather all performance-related data"""
        return {
            "strategy_selection": shared.get("strategy_selection"),
            "query_features": shared.get("query_features"), 
            "quality_assessment": shared.get("quality_assessment"),
            "execution_metadata": shared.get("execution_metadata", {}),
            "session_start_time": shared.get("session_start_time", time.time()),
            "response_generated_at": shared.get("response_generated_at", time.time())
        }
    
    def exec(self, performance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process and record performance metrics"""
        print(f"📊 Recording performance metrics...")
        
        # Calculate metrics
        total_time = performance_data["response_generated_at"] - performance_data["session_start_time"]
        
        strategy_selection = performance_data.get("strategy_selection")
        quality_assessment = performance_data.get("quality_assessment")
        
        success = quality_assessment and quality_assessment.get("overall_score", 0) >= QUALITY_CONFIG["thresholds"]["minimum_acceptable"]
        
        metrics = {
            "timestamp": time.time(),
            "total_response_time": total_time,
            "strategy_used": strategy_selection.primary_strategy.value if strategy_selection else "unknown",
            "strategy_confidence": strategy_selection.confidence if strategy_selection else 0.0,
            "quality_score": quality_assessment.get("overall_score", 0) if quality_assessment else 0.0,
            "quality_assessment": quality_assessment.get("assessment", "unknown") if quality_assessment else "unknown",
            "success": success,
            "execution_metadata": performance_data.get("execution_metadata", {})
        }
        
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Success: {success}")
        print(f"   Quality: {metrics['quality_score']:.3f}")
        
        return metrics
    
    def post(self, shared: Dict[str, Any], prep_res: Dict[str, Any], exec_res: Dict[str, Any]) -> str:
        """Store performance metrics and optionally save to file"""
        shared["performance_metrics"] = exec_res
        
        # Add to performance history
        if "performance_history" not in shared:
            shared["performance_history"] = []
        shared["performance_history"].append(exec_res)
        
        print(f"✅ Performance tracking complete")
        return "default"

# Utility function to test individual nodes
def test_nodes():
    """Test individual nodes with sample data"""
    print("🧪 Testing Individual Nodes")
    print("=" * 50)
    
    # Sample shared state
    shared = {
        "query": "What are the main differences between transformers and RNNs?",
        "conversation_history": [],
        "session_start_time": time.time()
    }
    
    # Test QueryAnalysisNode
    print("\n🔍 Testing QueryAnalysisNode...")
    query_node = QueryAnalysisNode()
    query_node.run(shared)
    
    # Test DocumentIndexingNode
    print("\n📚 Testing DocumentIndexingNode...")
    index_node = DocumentIndexingNode()
    index_node.run(shared)
    
    # Test StrategySelectionNode
    print("\n🎯 Testing StrategySelectionNode...")
    strategy_node = StrategySelectionNode()
    strategy_node.run(shared)
    
    # Test RAGExecutionNode
    print("\n🚀 Testing RAGExecutionNode...")
    rag_node = RAGExecutionNode()
    rag_node.run(shared)
    
    # Test ResponseGenerationNode
    print("\n📝 Testing ResponseGenerationNode...")
    response_node = ResponseGenerationNode()
    response_node.run(shared)
    
    # Test QualityAssessmentNode
    print("\n⭐ Testing QualityAssessmentNode...")
    quality_node = QualityAssessmentNode()
    quality_node.run(shared)
    
    # Test PerformanceTrackingNode
    print("\n📊 Testing PerformanceTrackingNode...")
    perf_node = PerformanceTrackingNode()
    perf_node.run(shared)
    
    print(f"\n✅ All nodes tested successfully!")
    print(f"Final response: {shared.get('response', 'No response generated')[:200]}...")

if __name__ == "__main__":
    test_nodes()