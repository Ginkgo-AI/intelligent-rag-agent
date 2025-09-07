"""
Main Application for Intelligent RAG Agent

This is the primary entry point for the Intelligent RAG Agent system.
It demonstrates different usage patterns and provides a CLI interface.
"""

import sys
import time
import argparse
from typing import List, Dict, Any
from flow import run_complete_rag_session, run_batch_queries
from config import SAMPLE_DOCUMENTS

def run_interactive_demo():
    """Run an interactive demonstration of the RAG agent"""
    print("🤖 Welcome to the Intelligent RAG Agent Demo!")
    print("=" * 60)
    print("This agent can automatically select the best RAG strategy based on your query.")
    print("Available strategies:")
    print("  • Simple Retrieval: For basic factual questions")
    print("  • Hybrid Search: For technical queries with specific terms")
    print("  • Multi-step Retrieval: For comparative and analytical questions")
    print("  • Query Decomposition: For complex multi-part questions")
    print("  • Contextual Refinement: For iterative information gathering")
    print("  • Multi-document Synthesis: For comprehensive analysis")
    print("\nTry asking different types of questions to see the strategy selection in action!")
    print("-" * 60)
    
    # Sample queries for users to try
    sample_queries = [
        "What is machine learning?",
        "Compare the performance of transformers versus RNNs in terms of parallel processing capabilities and long-range dependency modeling",
        "How do neural networks work and what are the key differences between CNN, RNN, and transformer architectures?",
        "Analyze the economic and environmental impacts of renewable energy adoption in developing countries",
        "What are the main ethical considerations in AI development?",
        "Explain quantum computing and how it might impact cryptography"
    ]
    
    print("\n💡 Sample queries to try:")
    for i, query in enumerate(sample_queries, 1):
        print(f"   {i}. {query}")
    
    conversation_history = []
    
    while True:
        print("\n" + "-" * 60)
        query = input("\n🎯 Enter your query (or 'quit' to exit, 'samples' to see examples): ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            break
        
        if query.lower() == 'samples':
            print("\n💡 Sample queries:")
            for i, sample_query in enumerate(sample_queries, 1):
                print(f"   {i}. {sample_query}")
            continue
        
        if not query:
            print("❌ Please enter a valid query.")
            continue
        
        try:
            print(f"\n🚀 Processing query: {query}")
            print("=" * 60)
            
            start_time = time.time()
            
            # Run the RAG session
            result = run_complete_rag_session(
                query=query,
                conversation_history=conversation_history
            )
            
            end_time = time.time()
            
            # Display results
            print(f"\n🎯 Strategy Selected: {result['strategy_used']}")
            print(f"📊 Strategy Confidence: {result['strategy_confidence']:.3f}")
            print(f"⭐ Response Quality: {result['quality_score']:.3f}")
            print(f"🔍 Documents Retrieved: {result['documents_retrieved']}")
            print(f"⏱️  Total Time: {end_time - start_time:.2f} seconds")
            
            print(f"\n🤖 Response:")
            print("-" * 40)
            print(result['response'])
            
            # Add to conversation history
            conversation_history.append(query)
            conversation_history.append(result['response'])
            
            # Keep history manageable
            if len(conversation_history) > 10:
                conversation_history = conversation_history[-10:]
            
        except KeyboardInterrupt:
            print("\n\n👋 Demo interrupted by user.")
            break
        except Exception as e:
            print(f"\n❌ Error processing query: {e}")
            print("Please try a different query or check your configuration.")
    
    print("\n👋 Thank you for trying the Intelligent RAG Agent!")

def run_benchmark_queries():
    """Run a set of benchmark queries to evaluate different strategy types"""
    print("📊 Running RAG Agent Benchmark")
    print("=" * 50)
    
    benchmark_queries = [
        {
            "query": "What is Python programming?",
            "expected_strategy": "simple_retrieval",
            "category": "Simple Factual"
        },
        {
            "query": "Compare machine learning and deep learning approaches for image classification",
            "expected_strategy": "multi_step_retrieval",
            "category": "Comparative Analysis"
        },
        {
            "query": "How do transformers work and what makes them different from RNNs and CNNs?",
            "expected_strategy": "query_decomposition", 
            "category": "Multi-part Technical"
        },
        {
            "query": "Explain the economic impact of artificial intelligence on developing nations",
            "expected_strategy": "multi_document_synthesis",
            "category": "Complex Analysis"
        },
        {
            "query": "What are neural networks in machine learning?",
            "expected_strategy": "hybrid_search",
            "category": "Technical Definition"
        },
        {
            "query": "Analyze the comprehensive implications of renewable energy adoption including economic costs, environmental benefits, policy considerations, and technological challenges across different geographical regions",
            "expected_strategy": "multi_document_synthesis",
            "category": "Comprehensive Analysis"
        }
    ]
    
    results = []
    total_start_time = time.time()
    
    for i, benchmark in enumerate(benchmark_queries, 1):
        print(f"\n🔍 Benchmark {i}/{len(benchmark_queries)}: {benchmark['category']}")
        print(f"Query: {benchmark['query'][:80]}...")
        print("-" * 50)
        
        try:
            result = run_complete_rag_session(benchmark['query'])
            
            success = result['strategy_used'] == benchmark['expected_strategy']
            
            benchmark_result = {
                'query': benchmark['query'],
                'category': benchmark['category'],
                'expected_strategy': benchmark['expected_strategy'],
                'actual_strategy': result['strategy_used'],
                'strategy_match': success,
                'strategy_confidence': result['strategy_confidence'],
                'quality_score': result['quality_score'],
                'execution_time': result['execution_time'],
                'documents_retrieved': result['documents_retrieved']
            }
            
            results.append(benchmark_result)
            
            print(f"✅ Expected: {benchmark['expected_strategy']}")
            print(f"🎯 Actual: {result['strategy_used']} {'✓' if success else '✗'}")
            print(f"📊 Confidence: {result['strategy_confidence']:.3f}")
            print(f"⭐ Quality: {result['quality_score']:.3f}")
            print(f"⏱️  Time: {result['execution_time']:.2f}s")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append({
                'query': benchmark['query'],
                'category': benchmark['category'],
                'expected_strategy': benchmark['expected_strategy'],
                'actual_strategy': 'error',
                'strategy_match': False,
                'error': str(e)
            })
    
    # Summary statistics
    total_time = time.time() - total_start_time
    successful_runs = [r for r in results if 'error' not in r]
    strategy_matches = [r for r in successful_runs if r['strategy_match']]
    
    print(f"\n📈 Benchmark Summary")
    print("=" * 50)
    print(f"Total Queries: {len(benchmark_queries)}")
    print(f"Successful Runs: {len(successful_runs)}/{len(benchmark_queries)}")
    print(f"Strategy Accuracy: {len(strategy_matches)}/{len(successful_runs)} ({len(strategy_matches)/max(len(successful_runs), 1)*100:.1f}%)")
    
    if successful_runs:
        avg_quality = sum(r['quality_score'] for r in successful_runs) / len(successful_runs)
        avg_confidence = sum(r['strategy_confidence'] for r in successful_runs) / len(successful_runs)
        avg_time = sum(r['execution_time'] for r in successful_runs) / len(successful_runs)
        
        print(f"Average Quality Score: {avg_quality:.3f}")
        print(f"Average Strategy Confidence: {avg_confidence:.3f}")
        print(f"Average Execution Time: {avg_time:.2f}s")
    
    print(f"Total Benchmark Time: {total_time:.2f}s")
    
    return results

def run_batch_demo():
    """Demonstrate batch processing capabilities"""
    print("📦 RAG Agent Batch Processing Demo")
    print("=" * 50)
    
    batch_queries = [
        "What is artificial intelligence?",
        "How do machine learning algorithms work?",
        "Compare supervised and unsupervised learning",
        "What are the applications of deep learning?",
        "Explain the concept of neural networks"
    ]
    
    print(f"Processing {len(batch_queries)} queries in batch mode...")
    print("-" * 30)
    
    start_time = time.time()
    results = run_batch_queries(batch_queries)
    total_time = time.time() - start_time
    
    # Display results
    for i, result in enumerate(results, 1):
        print(f"\n📝 Query {i}: {result['query'][:50]}...")
        print(f"   Strategy: {result['strategy_used']}")
        print(f"   Quality: {result['quality_score']:.3f}")
        print(f"   Time: {result['execution_time']:.2f}s")
        print(f"   Response: {result['response'][:100]}...")
    
    print(f"\n✅ Batch processing complete!")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time per query: {total_time/len(batch_queries):.2f}s")

def run_strategy_comparison():
    """Compare how different strategies handle the same query"""
    print("⚔️  Strategy Comparison Demo")
    print("=" * 50)
    
    # This would require modifying the system to force specific strategies
    # For now, we'll show how the same query might be handled differently
    
    test_query = "How do transformers compare to RNNs in natural language processing?"
    
    print(f"Analyzing how different strategies would handle:")
    print(f"'{test_query}'")
    print("-" * 50)
    
    # Run the query and show the selected strategy
    result = run_complete_rag_session(test_query)
    
    print(f"🎯 Selected Strategy: {result['strategy_used']}")
    print(f"📊 Confidence: {result['strategy_confidence']:.3f}")
    print(f"⭐ Quality: {result['quality_score']:.3f}")
    print(f"📄 Documents: {result['documents_retrieved']}")
    
    print(f"\n🤖 Response Preview:")
    print(result['response'][:300] + "..." if len(result['response']) > 300 else result['response'])

def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(
        description="Intelligent RAG Agent - Automatically selects optimal retrieval strategies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                    # Interactive demo
  python main.py --query "What is machine learning?"  # Single query
  python main.py --benchmark                        # Run benchmark tests
  python main.py --batch                           # Batch processing demo
  python main.py --compare                         # Strategy comparison
        """
    )
    
    parser.add_argument(
        '--query', 
        type=str, 
        help='Process a single query'
    )
    
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Run benchmark evaluation'
    )
    
    parser.add_argument(
        '--batch',
        action='store_true', 
        help='Run batch processing demo'
    )
    
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Run strategy comparison demo'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Reduce output verbosity'
    )
    
    args = parser.parse_args()
    
    # Check for OpenAI API key
    import os
    if not os.environ.get("OPENAI_API_KEY", "").startswith("sk-"):
        print("⚠️  WARNING: OpenAI API key not found or invalid!")
        print("Please set your API key: export OPENAI_API_KEY='your-key-here'")
        print("The system will use mock responses for demonstration.")
        print()
    
    try:
        if args.query:
            # Single query mode
            print("🤖 Processing single query...")
            result = run_complete_rag_session(args.query)
            print(f"\n🎯 Strategy: {result['strategy_used']}")
            print(f"⭐ Quality: {result['quality_score']:.3f}")
            print(f"\n🤖 Response:\n{result['response']}")
            
        elif args.benchmark:
            # Benchmark mode
            run_benchmark_queries()
            
        elif args.batch:
            # Batch processing mode
            run_batch_demo()
            
        elif args.compare:
            # Strategy comparison mode
            run_strategy_comparison()
            
        else:
            # Default: Interactive demo
            run_interactive_demo()
            
    except KeyboardInterrupt:
        print("\n\n👋 Application interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Application error: {e}")
        if not args.quiet:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()