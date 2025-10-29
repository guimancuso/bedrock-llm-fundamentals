"""
Ejemplo Simple: Rerank en Amazon Bedrock

Este ejemplo demuestra cómo usar rerank para mejorar resultados de búsqueda.
"""

import boto3
import json
import sys
from dotenv import load_dotenv
load_dotenv()

from utils.aws_validator import validar_antes_de_executar


def exemplo_1_rerank_basico():
    """
    EJEMPLO 1: Rerank básico

    ¿Qué es rerank?
    - Toma una lista de documentos
    - Reordena por relevancia en relación a una pregunta
    - Más preciso que similaridad de embeddings simple
    """
    print("\n" + "=" * 80)
    print("EJEMPLO 1: Rerank Básico")
    print("=" * 80)

    # Pregunta y documentos
    pergunta = "¿Cómo mejorar el rendimiento de aplicaciones?"

    documentos = [
        "AWS ofrece varios tipos de instancias EC2",
        "Lambda permite ejecutar código sin administrar servidores",
        "CloudWatch monitorea rendimiento en tiempo real",
        "S3 es un servicio de almacenamiento de objetos",
        "Cache puede reducir latencia de APIs significativamente",
        "DynamoDB ofrece latencia de milisegundos"
    ]

    print(f"\n❓ Pregunta: '{pergunta}'")
    print(f"\n📚 {len(documentos)} documentos para reordenar:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    # Cliente Bedrock
    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    print("\n⏳ Reordenando por relevancia...")

    # Llama Cohere Rerank
    body = json.dumps({
        "api_version": 2,
        "query": pergunta,
        "documents": documentos,
        "top_n": 3  # Retorna solo top 3
    })

    response = bedrock.invoke_model(
        modelId="cohere.rerank-v3-5:0",
        body=body
    )

    result = json.loads(response['body'].read())
    resultados = result['results']

    print(f"\n🎯 Top 3 documentos más relevantes:")
    print()
    for i, res in enumerate(resultados, 1):
        score = res['relevance_score']
        doc = documentos[res['index']]  # Obtiene documento original por índice
        emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"

        print(f"{emoji} {i}º lugar [Score: {score:.4f}]")
        print(f"      {doc}")
        print()

    print("🤖 Modelo usado: cohere.rerank-v3-5:0")
    print("\n💡 Los documentos sobre monitoreo y cache fueron priorizados")
    print("   ¡porque son más relevantes para mejorar rendimiento!")


def exemplo_2_comparacao_com_sem_rerank():
    """
    EJEMPLO 2: Comparación - Con y Sin Rerank

    Demuestra la diferencia entre:
    1. Búsqueda simple por embeddings
    2. Búsqueda con embeddings + rerank
    """
    print("\n" + "=" * 80)
    print("EJEMPLO 2: Comparación - Con vs Sin Rerank")
    print("=" * 80)

    import numpy as np

    pergunta = "¿Cuál es la mejor base de datos para análisis de datos?"

    documentos = [
        "DynamoDB es una base de datos NoSQL totalmente administrada",
        "Redshift está optimizado para data warehousing y analytics",
        "S3 ofrece almacenamiento de objetos escalable",
        "Aurora Serverless escala automáticamente",
        "Athena permite queries SQL directo en S3 para análisis",
        "RDS soporta varios engines de base de datos relacional"
    ]

    print(f"\n❓ Pregunta: '{pergunta}'")
    print(f"\n📚 Documentos:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # ========================================================================
    # MÉTODO 1: Solo Embeddings (similaridad simple)
    # ========================================================================
    print("\n" + "-" * 80)
    print("MÉTODO 1: Búsqueda por Embeddings (sin rerank)")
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

    # Genera embeddings
    emb_pergunta = gerar_embedding(pergunta)
    embs_docs = [gerar_embedding(doc) for doc in documentos]

    # Calcula similaridad
    resultados_embedding = []
    for i, emb_doc in enumerate(embs_docs):
        score = float(np.dot(emb_pergunta, emb_doc))
        resultados_embedding.append((i, score, documentos[i]))

    resultados_embedding.sort(key=lambda x: x[1], reverse=True)

    print("\n📊 Top 3 (solo embeddings):")
    for pos, (idx, score, doc) in enumerate(resultados_embedding[:3], 1):
        print(f"   {pos}. [Score: {score:.4f}] {doc}")
    print("\n🤖 Modelo usado: amazon.titan-embed-text-v2:0 (256 dimensiones)")

    # ========================================================================
    # MÉTODO 2: Embeddings + Rerank
    # ========================================================================
    print("\n" + "-" * 80)
    print("MÉTODO 2: Búsqueda con Embeddings + Rerank")
    print("-" * 80)

    # Obtiene top 5 de la búsqueda por embeddings
    top5_docs = [doc for _, _, doc in resultados_embedding[:5]]

    # Aplica rerank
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

    print("\n📊 Top 3 (con rerank):")
    for pos, res in enumerate(resultados_rerank, 1):
        score = res['relevance_score']
        doc = top5_docs[res['index']]  # Obtiene documento original por índice
        print(f"   {pos}. [Score: {score:.4f}] {doc}")
    print("\n🤖 Modelos usados:")
    print("   - Embedding: amazon.titan-embed-text-v2:0 (256 dimensiones)")
    print("   - Rerank: cohere.rerank-v3-5:0")

    # ========================================================================
    # Comparación
    # ========================================================================
    print("\n" + "=" * 80)
    print("💡 ANÁLISIS:")
    print("=" * 80)
    print("\nCon rerank, los documentos sobre análisis de datos (Redshift, Athena)")
    print("fueron priorizados, pues el modelo entiende mejor el contexto de la pregunta.")
    print("\nRerank es especialmente útil para:")
    print("  • Preguntas complejas")
    print("  • Cuando se necesita alta precisión")
    print("  • RAG (Retrieval Augmented Generation)")


def exemplo_3_caso_uso_rag():
    """
    EJEMPLO 3: Caso de uso práctico - RAG

    Pipeline completo:
    1. Búsqueda inicial retorna 10 documentos (recall alto)
    2. Rerank selecciona los 3 mejores (precisión alta)
    3. Envía al LLM para generar respuesta
    """
    print("\n" + "=" * 80)
    print("EJEMPLO 3: Pipeline RAG (Retrieval Augmented Generation)")
    print("=" * 80)

    pergunta = "¿Cómo funcionan los Lambda authorizers?"

    # Simulando una base mayor de documentos
    documentos = [
        "API Gateway soporta autenticación vía IAM, Cognito y Lambda authorizers",
        "Lambda ejecuta código en respuesta a eventos sin administrar servidores",
        "S3 ofrece versionamiento para control de cambios",
        "Lambda authorizers permiten lógica personalizada de autenticación",
        "CloudWatch almacena logs y métricas de aplicaciones",
        "Cognito administra autenticación con OAuth y OpenID Connect",
        "DynamoDB soporta transacciones ACID",
        "Lambda authorizers pueden validar tokens JWT personalizados",
        "EC2 ofrece control total sobre instancias virtuales",
        "API Keys en API Gateway son una forma simple de control de acceso"
    ]

    print(f"\n❓ Pregunta del usuario: '{pergunta}'")
    print(f"\n📚 Base de conocimiento: {len(documentos)} documentos")
    print("\nDocumentos disponibles:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Etapa 1: Búsqueda inicial (simulada - obteniendo algunos candidatos)
    print("\n📊 Etapa 1: Búsqueda inicial")
    print("   (En producción, usaría búsqueda vectorial en la base de datos)")
    print(f"   Recuperados: {len(documentos)} documentos candidatos")

    # Etapa 2: Rerank para seleccionar los mejores
    print("\n⚡ Etapa 2: Reranking para seleccionar los más relevantes")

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

    print(f"   Seleccionados: {len(resultados)} documentos más relevantes")

    # Etapa 3: Mostrar documentos que irían al LLM
    print("\n📄 Etapa 3: Documentos que serían enviados al LLM:")
    print()
    for i, res in enumerate(resultados, 1):
        doc = documentos[res['index']]  # Obtiene documento original por índice
        score = res['relevance_score']
        print(f"   {i}. [{score:.4f}] {doc}")

    print("\n🤖 Etapa 4: Generando respuesta con LLM...")
    print()

    # Monta el contexto con los documentos más relevantes
    contexto = "\n".join([
        f"- {documentos[res['index']]}"
        for res in resultados
    ])

    # Prompt para el LLM
    prompt = f"""Eres un asistente técnico especializado en AWS.

Contexto relevante:
{contexto}

Pregunta: {pergunta}

Instrucciones:
- Responde de forma concisa y técnica
- Usa solo la información del contexto proporcionado
- Sé específico sobre Lambda authorizers

Respuesta:"""

    # Llama al modelo Claude en Bedrock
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

    print("   📝 Respuesta generada por el LLM:")
    print()
    for linha in resposta_final.split('\n'):
        if linha.strip():
            print(f"   {linha}")
    print()

    print("\n🤖 Modelos usados en el pipeline:")
    print("   - Rerank: cohere.rerank-v3-5:0")
    print("   - LLM: anthropic.claude-3-haiku-20240307-v1:0")

    print("\n" + "=" * 80)
    print("✅ BENEFICIOS DEL RERANK EN RAG:")
    print("=" * 80)
    print("  • Reduce tokens enviados al LLM (menor costo)")
    print("  • Mejora calidad de la respuesta (contexto más relevante)")
    print("  • Disminuye latencia (menos datos para procesar)")
    print("  • Aumenta precisión (documentos realmente relevantes)")


def main():
    """Ejecuta todos los ejemplos"""

    # Validación de credenciales
    print("Validando credenciales AWS...\n")
    if not validar_antes_de_executar(
        region_name="us-east-1",
        modelos=[
            "cohere.rerank-v3-5:0",
            "amazon.titan-embed-text-v2:0",
            "anthropic.claude-3-haiku-20240307-v1:0"
        ]
    ):
        print("\n❌ Configura tus credenciales AWS antes de continuar.")
        print("Ejecuta: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("EJEMPLOS SIMPLES DE RERANK - AMAZON BEDROCK")
    print("=" * 80)
    print("\nRegión: us-east-1")
    print("Modelo: Cohere Rerank 3.5")

    try:
        # Ejecuta ejemplos
        exemplo_1_rerank_basico()
        exemplo_2_comparacao_com_sem_rerank()
        exemplo_3_caso_uso_rag()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nConsejo: Verifica si los modelos están habilitados:")
        print("      python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
