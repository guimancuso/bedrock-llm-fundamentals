"""
Simple Example: Rerank in Amazon Bedrock

This example demonstrates how to use rerank to improve search results.
"""

import boto3
import json
import sys
from dotenv import load_dotenv
load_dotenv()

from utils.aws_validator import validar_antes_de_executar


def exemplo_1_rerank_basico():
    """
    EXAMPLE 1: Basic Rerank

    What is rerank?
    - Takes a list of documents
    - Reorders by relevance to a question
    - More accurate than simple embedding similarity
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Basic Rerank")
    print("=" * 80)

    # Question and documents
    pergunta = "How to improve application performance?"

    documentos = [
        "AWS offers several types of EC2 instances",
        "Lambda allows you to run code without managing servers",
        "CloudWatch monitors performance in real time",
        "S3 is an object storage service",
        "Cache can significantly reduce API latency",
        "DynamoDB offers millisecond latency"
    ]

    print(f"\n❓ Question: '{pergunta}'")
    print(f"\n📚 {len(documentos)} documents to reorder:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    # Bedrock client
    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    print("\n⏳ Reordering by relevance...")

    # Call Cohere Rerank
    body = json.dumps({
        "api_version": 2,
        "query": pergunta,
        "documents": documentos,
        "top_n": 3  # Returns only top 3
    })

    response = bedrock.invoke_model(
        modelId="cohere.rerank-v3-5:0",
        body=body
    )

    result = json.loads(response['body'].read())
    resultados = result['results']

    print(f"\n🎯 Top 3 most relevant documents:")
    print()
    for i, res in enumerate(resultados, 1):
        score = res['relevance_score']
        doc = documentos[res['index']]  # Gets original document by index
        emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"

        print(f"{emoji} {i}º place [Score: {score:.4f}]")
        print(f"      {doc}")
        print()

    print("🤖 Model used: cohere.rerank-v3-5:0")
    print("\n💡 Documents about monitoring and cache were prioritized")
    print("   because they are more relevant for improving performance!")


def exemplo_2_comparacao_com_sem_rerank():
    """
    EXAMPLE 2: Comparison - With and Without Rerank

    Demonstrates the difference between:
    1. Simple embedding search
    2. Search with embeddings + rerank
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Comparison - With vs Without Rerank")
    print("=" * 80)

    import numpy as np

    pergunta = "What is the best database for data analysis?"

    documentos = [
        "DynamoDB is a fully managed NoSQL database",
        "Redshift is optimized for data warehousing and analytics",
        "S3 offers scalable object storage",
        "Aurora Serverless scales automatically",
        "Athena allows SQL queries directly on S3 for analysis",
        "RDS supports various relational database engines"
    ]

    print(f"\n❓ Question: '{pergunta}'")
    print(f"\n📚 Documents:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # ========================================================================
    # METHOD 1: Embeddings Only (simple similarity)
    # ========================================================================
    print("\n" + "-" * 80)
    print("METHOD 1: Embedding Search (without rerank)")
    print("-" * 80)

    def gerar_embedding(texto):
        body = json.dumps({
            "inputText": texto,
            "dimensions": 256,
            "normalize": True
        })
        response = bedrock.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=body
        )
        return json.loads(response['body'].read())['embedding']

    # Generate embeddings
    emb_pergunta = gerar_embedding(pergunta)
    embs_docs = [gerar_embedding(doc) for doc in documentos]

    # Calculate similarity
    resultados_embedding = []
    for i, emb_doc in enumerate(embs_docs):
        score = float(np.dot(emb_pergunta, emb_doc))
        resultados_embedding.append((i, score, documentos[i]))

    resultados_embedding.sort(key=lambda x: x[1], reverse=True)

    print("\n📊 Top 3 (embeddings only):")
    for pos, (idx, score, doc) in enumerate(resultados_embedding[:3], 1):
        print(f"   {pos}. [Score: {score:.4f}] {doc}")
    print("\n🤖 Model used: amazon.titan-embed-text-v2:0 (256 dimensions)")

    # ========================================================================
    # METHOD 2: Embeddings + Rerank
    # ========================================================================
    print("\n" + "-" * 80)
    print("METHOD 2: Search with Embeddings + Rerank")
    print("-" * 80)

    # Get top 5 from embedding search
    top5_docs = [doc for _, _, doc in resultados_embedding[:5]]

    # Apply rerank
    body = json.dumps({
        "api_version": 2,
        "query": pergunta,
        "documents": top5_docs,
        "top_n": 3
    })

    response = bedrock.invoke_model(
        modelId="cohere.rerank-v3-5:0",
        body=body
    )

    resultados_rerank = json.loads(response['body'].read())['results']

    print("\n📊 Top 3 (with rerank):")
    for pos, res in enumerate(resultados_rerank, 1):
        score = res['relevance_score']
        doc = top5_docs[res['index']]  # Gets original document by index
        print(f"   {pos}. [Score: {score:.4f}] {doc}")
    print("\n🤖 Models used:")
    print("   - Embedding: amazon.titan-embed-text-v2:0 (256 dimensions)")
    print("   - Rerank: cohere.rerank-v3-5:0")

    # ========================================================================
    # Comparison
    # ========================================================================
    print("\n" + "=" * 80)
    print("💡 ANALYSIS:")
    print("=" * 80)
    print("\nWith rerank, documents about data analysis (Redshift, Athena)")
    print("were prioritized, as the model better understands the question's context.")
    print("\nRerank is especially useful for:")
    print("  • Complex questions")
    print("  • When high precision is needed")
    print("  • RAG (Retrieval Augmented Generation)")


def exemplo_3_caso_uso_rag():
    """
    EXAMPLE 3: Practical use case - RAG

    Complete pipeline:
    1. Initial search returns 10 documents (high recall)
    2. Rerank selects the 3 best (high precision)
    3. Sends to LLM to generate response
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 3: RAG Pipeline (Retrieval Augmented Generation)")
    print("=" * 80)

    pergunta = "How do Lambda authorizers work?"

    # Simulating a larger document base
    documentos = [
        "API Gateway supports authentication via IAM, Cognito and Lambda authorizers",
        "Lambda executes code in response to events without managing servers",
        "S3 offers versioning for change control",
        "Lambda authorizers allow custom authentication logic",
        "CloudWatch stores application logs and metrics",
        "Cognito manages authentication with OAuth and OpenID Connect",
        "DynamoDB supports ACID transactions",
        "Lambda authorizers can validate custom JWT tokens",
        "EC2 offers full control over virtual instances",
        "API Keys in API Gateway are a simple form of access control"
    ]

    print(f"\n❓ User question: '{pergunta}'")
    print(f"\n📚 Knowledge base: {len(documentos)} documents")
    print("\nAvailable documents:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Step 1: Initial search (simulated - getting some candidates)
    print("\n📊 Step 1: Initial search")
    print("   (In production, would use vector search in database)")
    print(f"   Retrieved: {len(documentos)} candidate documents")

    # Step 2: Rerank to select the best ones
    print("\n⚡ Step 2: Reranking to select the most relevant")

    body = json.dumps({
        "api_version": 2,
        "query": pergunta,
        "documents": documentos,
        "top_n": 3
    })

    response = bedrock.invoke_model(
        modelId="cohere.rerank-v3-5:0",
        body=body
    )

    resultados = json.loads(response['body'].read())['results']

    print(f"   Selected: {len(resultados)} most relevant documents")

    # Step 3: Show documents that would go to the LLM
    print("\n📄 Step 3: Documents to be sent to LLM:")
    print()
    for i, res in enumerate(resultados, 1):
        doc = documentos[res['index']]  # Gets original document by index
        score = res['relevance_score']
        print(f"   {i}. [{score:.4f}] {doc}")

    print("\n🤖 Step 4: Generating response with LLM...")
    print()

    # Build context with most relevant documents
    contexto = "\n".join([
        f"- {documentos[res['index']]}"
        for res in resultados
    ])

    # Prompt for the LLM
    prompt = f"""You are a technical assistant specialized in AWS.

Relevant context:
{contexto}

Question: {pergunta}

Instructions:
- Answer concisely and technically
- Use only information from the provided context
- Be specific about Lambda authorizers

Answer:"""

    # Call Claude model on Bedrock
    body_llm = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 500,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.7
    })

    response_llm = bedrock.invoke_model(
        modelId="anthropic.claude-3-haiku-20240307-v1:0",
        body=body_llm
    )

    result_llm = json.loads(response_llm['body'].read())
    resposta_final = result_llm['content'][0]['text']

    print("   📝 Response generated by LLM:")
    print()
    for linha in resposta_final.split('\n'):
        if linha.strip():
            print(f"   {linha}")
    print()

    print("\n🤖 Models used in pipeline:")
    print("   - Rerank: cohere.rerank-v3-5:0")
    print("   - LLM: anthropic.claude-3-haiku-20240307-v1:0")

    print("\n" + "=" * 80)
    print("✅ BENEFITS OF RERANK IN RAG:")
    print("=" * 80)
    print("  • Reduces tokens sent to LLM (lower cost)")
    print("  • Improves response quality (more relevant context)")
    print("  • Decreases latency (less data to process)")
    print("  • Increases precision (truly relevant documents)")


def main():
    """Runs all examples"""

    # Credential validation
    print("Validating AWS credentials...\n")
    if not validar_antes_de_executar(
        region_name="us-east-1",
        modelos=[
            "cohere.rerank-v3-5:0",
            "amazon.titan-embed-text-v2:0",
            "anthropic.claude-3-haiku-20240307-v1:0"
        ]
    ):
        print("\n❌ Configure your AWS credentials before continuing.")
        print("Run: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("SIMPLE RERANK EXAMPLES - AMAZON BEDROCK")
    print("=" * 80)
    print("\nRegion: us-east-1")
    print("Model: Cohere Rerank 3.5")

    try:
        # Run examples
        exemplo_1_rerank_basico()
        exemplo_2_comparacao_com_sem_rerank()
        exemplo_3_caso_uso_rag()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTip: Check if models are enabled:")
        print("      python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
