"""
Exemplo Simples: Rerank no Amazon Bedrock

Este exemplo demonstra como usar rerank para melhorar resultados de busca.
"""

import boto3
import json
import sys
from dotenv import load_dotenv
load_dotenv()

from utils.aws_validator import validar_antes_de_executar


def exemplo_1_rerank_basico():
    """
    EXEMPLO 1: Rerank básico

    O que é rerank?
    - Pega uma lista de documentos
    - Reordena por relevância em relação a uma pergunta
    - Mais preciso que similaridade de embeddings simples
    """
    print("\n" + "=" * 80)
    print("EXEMPLO 1: Rerank Básico")
    print("=" * 80)

    # Pergunta e documentos
    pergunta = "Como melhorar performance de aplicações?"

    documentos = [
        "AWS oferece vários tipos de instâncias EC2",
        "Lambda permite executar código sem gerenciar servidores",
        "CloudWatch monitora performance em tempo real",
        "S3 é um serviço de armazenamento de objetos",
        "Cache pode reduzir latência de APIs significativamente",
        "DynamoDB oferece latência de milissegundos"
    ]

    print(f"\n❓ Pergunta: '{pergunta}'")
    print(f"\n📚 {len(documentos)} documentos para reordenar:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    # Cliente Bedrock
    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    print("\n⏳ Reordenando por relevância...")

    # Chama Cohere Rerank
    body = json.dumps({
        "api_version": 2,
        "query": pergunta,
        "documents": documentos,
        "top_n": 3  # Retorna apenas top 3
    })

    response = bedrock.invoke_model(
        modelId="cohere.rerank-v3-5:0",
        body=body
    )

    result = json.loads(response['body'].read())
    resultados = result['results']

    print(f"\n🎯 Top 3 documentos mais relevantes:")
    print()
    for i, res in enumerate(resultados, 1):
        score = res['relevance_score']
        doc = documentos[res['index']]  # Pega documento original pelo índice
        emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"

        print(f"{emoji} {i}º lugar [Score: {score:.4f}]")
        print(f"      {doc}")
        print()

    print("🤖 Modelo usado: cohere.rerank-v3-5:0")
    print("\n💡 Os documentos sobre monitoramento e cache foram priorizados")
    print("   pois são mais relevantes para melhorar performance!")


def exemplo_2_comparacao_com_sem_rerank():
    """
    EXEMPLO 2: Comparação - Com e Sem Rerank

    Demonstra a diferença entre:
    1. Busca simples por embeddings
    2. Busca com embeddings + rerank
    """
    print("\n" + "=" * 80)
    print("EXEMPLO 2: Comparação - Com vs Sem Rerank")
    print("=" * 80)

    import numpy as np

    pergunta = "Qual o melhor banco de dados para análise de dados?"

    documentos = [
        "DynamoDB é um banco NoSQL totalmente gerenciado",
        "Redshift é otimizado para data warehousing e analytics",
        "S3 oferece armazenamento de objetos escalável",
        "Aurora Serverless escala automaticamente",
        "Athena permite queries SQL direto no S3 para análise",
        "RDS suporta vários engines de banco relacional"
    ]

    print(f"\n❓ Pergunta: '{pergunta}'")
    print(f"\n📚 Documentos:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # ========================================================================
    # MÉTODO 1: Apenas Embeddings (similaridade simples)
    # ========================================================================
    print("\n" + "-" * 80)
    print("MÉTODO 1: Busca por Embeddings (sem rerank)")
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

    # Gera embeddings
    emb_pergunta = gerar_embedding(pergunta)
    embs_docs = [gerar_embedding(doc) for doc in documentos]

    # Calcula similaridade
    resultados_embedding = []
    for i, emb_doc in enumerate(embs_docs):
        score = float(np.dot(emb_pergunta, emb_doc))
        resultados_embedding.append((i, score, documentos[i]))

    resultados_embedding.sort(key=lambda x: x[1], reverse=True)

    print("\n📊 Top 3 (apenas embeddings):")
    for pos, (idx, score, doc) in enumerate(resultados_embedding[:3], 1):
        print(f"   {pos}. [Score: {score:.4f}] {doc}")
    print("\n🤖 Modelo usado: amazon.titan-embed-text-v2:0 (256 dimensões)")

    # ========================================================================
    # MÉTODO 2: Embeddings + Rerank
    # ========================================================================
    print("\n" + "-" * 80)
    print("MÉTODO 2: Busca com Embeddings + Rerank")
    print("-" * 80)

    # Pega top 5 da busca por embeddings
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

    print("\n📊 Top 3 (com rerank):")
    for pos, res in enumerate(resultados_rerank, 1):
        score = res['relevance_score']
        doc = top5_docs[res['index']]  # Pega documento original pelo índice
        print(f"   {pos}. [Score: {score:.4f}] {doc}")
    print("\n🤖 Modelos usados:")
    print("   - Embedding: amazon.titan-embed-text-v2:0 (256 dimensões)")
    print("   - Rerank: cohere.rerank-v3-5:0")

    # ========================================================================
    # Comparação
    # ========================================================================
    print("\n" + "=" * 80)
    print("💡 ANÁLISE:")
    print("=" * 80)
    print("\nCom rerank, os documentos sobre análise de dados (Redshift, Athena)")
    print("foram priorizados, pois o modelo entende melhor o contexto da pergunta.")
    print("\nRerank é especialmente útil para:")
    print("  • Perguntas complexas")
    print("  • Quando precisa de alta precisão")
    print("  • RAG (Retrieval Augmented Generation)")


def exemplo_3_caso_uso_rag():
    """
    EXEMPLO 3: Caso de uso prático - RAG

    Pipeline completo:
    1. Busca inicial retorna 10 documentos (recall alto)
    2. Rerank seleciona os 3 melhores (precisão alta)
    3. Envia para LLM gerar resposta
    """
    print("\n" + "=" * 80)
    print("EXEMPLO 3: Pipeline RAG (Retrieval Augmented Generation)")
    print("=" * 80)

    pergunta = "Como funcionam os Lambda authorizers?"

    # Simulando uma base maior de documentos
    documentos = [
        "API Gateway suporta autenticação via IAM, Cognito e Lambda authorizers",
        "Lambda executa código em resposta a eventos sem gerenciar servidores",
        "S3 oferece versionamento para controle de mudanças",
        "Lambda authorizers permitem lógica customizada de autenticação",
        "CloudWatch armazena logs e métricas de aplicações",
        "Cognito gerencia autenticação com OAuth e OpenID Connect",
        "DynamoDB suporta transações ACID",
        "Lambda authorizers podem validar tokens JWT customizados",
        "EC2 oferece controle total sobre instâncias virtuais",
        "API Keys no API Gateway são uma forma simples de controle de acesso"
    ]

    print(f"\n❓ Pergunta do usuário: '{pergunta}'")
    print(f"\n📚 Base de conhecimento: {len(documentos)} documentos")
    print("\nDocumentos disponíveis:")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Etapa 1: Busca inicial (simulada - pegando alguns candidatos)
    print("\n📊 Etapa 1: Busca inicial")
    print("   (Em produção, usaria busca vetorial no banco)")
    print(f"   Recuperados: {len(documentos)} documentos candidatos")

    # Etapa 2: Rerank para selecionar os melhores
    print("\n⚡ Etapa 2: Reranking para selecionar os mais relevantes")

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

    print(f"   Selecionados: {len(resultados)} documentos mais relevantes")

    # Etapa 3: Mostrar documentos que iriam para o LLM
    print("\n📄 Etapa 3: Documentos que seriam enviados ao LLM:")
    print()
    for i, res in enumerate(resultados, 1):
        doc = documentos[res['index']]  # Pega documento original pelo índice
        score = res['relevance_score']
        print(f"   {i}. [{score:.4f}] {doc}")

    print("\n🤖 Etapa 4: Gerando resposta com LLM...")
    print()

    # Monta o contexto com os documentos mais relevantes
    contexto = "\n".join([
        f"- {documentos[res['index']]}"
        for res in resultados
    ])

    # Prompt para o LLM
    prompt = f"""Você é um assistente técnico especializado em AWS.

Contexto relevante:
{contexto}

Pergunta: {pergunta}

Instruções:
- Responda de forma concisa e técnica
- Use apenas as informações do contexto fornecido
- Seja específico sobre Lambda authorizers

Resposta:"""

    # Chama o modelo Claude no Bedrock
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

    print("   📝 Resposta gerada pelo LLM:")
    print()
    for linha in resposta_final.split('\n'):
        if linha.strip():
            print(f"   {linha}")
    print()

    print("\n🤖 Modelos usados no pipeline:")
    print("   - Rerank: cohere.rerank-v3-5:0")
    print("   - LLM: anthropic.claude-3-haiku-20240307-v1:0")

    print("\n" + "=" * 80)
    print("✅ BENEFÍCIOS DO RERANK EM RAG:")
    print("=" * 80)
    print("  • Reduz tokens enviados ao LLM (menor custo)")
    print("  • Melhora qualidade da resposta (contexto mais relevante)")
    print("  • Diminui latência (menos dados para processar)")
    print("  • Aumenta precisão (documentos realmente relevantes)")


def main():
    """Executa todos os exemplos"""

    # Validação de credenciais
    print("Validando credenciais AWS...\n")
    if not validar_antes_de_executar(
        region_name="us-east-1",
        modelos=[
            "cohere.rerank-v3-5:0",
            "amazon.titan-embed-text-v2:0",
            "anthropic.claude-3-haiku-20240307-v1:0"
        ]
    ):
        print("\n❌ Configure suas credenciais AWS antes de continuar.")
        print("Execute: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("EXEMPLOS SIMPLES DE RERANK - AMAZON BEDROCK")
    print("=" * 80)
    print("\nRegião: us-east-1")
    print("Modelo: Cohere Rerank 3.5")

    try:
        # Executa exemplos
        exemplo_1_rerank_basico()
        exemplo_2_comparacao_com_sem_rerank()
        exemplo_3_caso_uso_rag()

    except Exception as e:
        print(f"\n❌ Erro: {e}")
        print("\nDica: Verifique se os modelos estão habilitados:")
        print("      python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
