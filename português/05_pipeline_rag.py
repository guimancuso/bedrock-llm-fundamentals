"""
Exemplo Completo: Pipeline RAG Simples

RAG = Retrieval Augmented Generation
Pipeline completo e claro de busca semântica com embeddings + rerank
"""

import boto3
import json
import numpy as np
import sys
from dotenv import load_dotenv

load_dotenv()

from utils.aws_validator import validar_antes_de_executar


class PipelineRAGSimples:
    """Pipeline RAG simplificado e claro"""

    def __init__(self):
        """Inicializa clientes Bedrock"""
        self.bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    def gerar_embedding(self, texto):
        """Gera embedding de um texto"""
        body = json.dumps({
            "inputText": texto,
            "dimensions": 256,
            "normalize": True
        })

        response = self.bedrock.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=body
        )

        return json.loads(response['body'].read())['embedding']

    def buscar_documentos(self, pergunta, documentos, top_k=5):
        """
        Busca documentos por similaridade

        Args:
            pergunta: Pergunta do usuário
            documentos: Lista de documentos
            top_k: Quantos documentos retornar

        Returns:
            Lista de (índice, score, documento)
        """
        print(f"   📊 Gerando embedding da pergunta...")
        emb_pergunta = self.gerar_embedding(pergunta)

        print(f"   📊 Gerando embeddings dos {len(documentos)} documentos...")
        embs_docs = [self.gerar_embedding(doc) for doc in documentos]

        print(f"   📊 Calculando similaridades...")
        resultados = []
        for i, emb_doc in enumerate(embs_docs):
            score = float(np.dot(emb_pergunta, emb_doc))
            resultados.append((i, score, documentos[i]))

        # Ordena por similaridade
        resultados.sort(key=lambda x: x[1], reverse=True)

        return resultados[:top_k]

    def reranquear(self, pergunta, documentos, top_n=3):
        """
        Rerank documentos para melhor precisão

        Args:
            pergunta: Pergunta do usuário
            documentos: Lista de documentos já filtrados
            top_n: Quantos documentos retornar

        Returns:
            Lista de documentos reranqueados
        """
        body = json.dumps({
            "api_version": 2,
            "query": pergunta,
            "documents": documentos,
            "top_n": top_n
        })

        response = self.bedrock.invoke_model(
            modelId="cohere.rerank-v3-5:0",
            body=body
        )

        results = json.loads(response['body'].read())['results']

        return [(r['relevance_score'], documentos[r['index']]) for r in results]

    def gerar_resposta(self, pergunta, documentos_relevantes):
        """
        Gera resposta usando LLM com documentos recuperados

        Args:
            pergunta: Pergunta do usuário
            documentos_relevantes: Lista de (score, documento) do rerank

        Returns:
            Resposta gerada pelo LLM
        """
        # Prepara contexto com os documentos
        contexto = "\n\n".join([
            f"Documento {i+1}:\n{doc}"
            for i, (score, doc) in enumerate(documentos_relevantes)
        ])

        # Monta o prompt
        prompt = f"""Você é um assistente especializado que responde perguntas com base nos documentos fornecidos.

DOCUMENTOS DE REFERÊNCIA:
{contexto}

PERGUNTA DO USUÁRIO:
{pergunta}

INSTRUÇÕES:
- Responda a pergunta usando APENAS as informações dos documentos acima
- Seja claro, objetivo e preciso
- Se a resposta não estiver nos documentos, diga que não tem informação suficiente
- Não invente informações que não estão nos documentos

RESPOSTA:"""

        # Prepara request para Claude 3 Sonnet
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1000,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.7,
            "top_p": 0.9
        })

        # Chama o modelo
        response = self.bedrock.invoke_model(
            modelId="anthropic.claude-3-sonnet-20240229-v1:0",
            body=body
        )

        # Extrai a resposta
        response_body = json.loads(response['body'].read())
        return response_body['content'][0]['text']

    def pipeline_completo(self, pergunta, documentos, gerar_resposta_llm=True):
        """
        Pipeline RAG completo

        Etapas:
        1. Busca por embeddings (recupera top 10)
        2. Rerank (seleciona top 3 mais relevantes)
        3. Gera resposta com LLM usando documentos recuperados

        Args:
            pergunta: Pergunta do usuário
            documentos: Base de conhecimento
            gerar_resposta_llm: Se True, gera resposta com LLM

        Returns:
            Tupla (documentos_finais, resposta_llm) ou apenas documentos_finais
        """
        print("\n" + "=" * 80)
        print("🔄 EXECUTANDO PIPELINE RAG")
        print("=" * 80)

        # Etapa 1: Busca por similaridade
        print("\n1️⃣ BUSCA POR EMBEDDINGS")
        print("   Objetivo: Recuperar documentos candidatos (recall alto)")

        docs_candidatos = self.buscar_documentos(
            pergunta=pergunta,
            documentos=documentos,
            top_k=10
        )

        print(f"   ✅ Recuperados: {len(docs_candidatos)} documentos")
        print(f"   🤖 Modelo: amazon.titan-embed-text-v2:0 (256 dimensões)")

        # Etapa 2: Rerank
        print("\n2️⃣ RERANK")
        print("   Objetivo: Selecionar os mais relevantes (precisão alta)")

        docs_para_rerank = [doc for _, _, doc in docs_candidatos]
        docs_finais = self.reranquear(
            pergunta=pergunta,
            documentos=docs_para_rerank,
            top_n=3
        )

        print(f"   ✅ Selecionados: {len(docs_finais)} documentos finais")
        print(f"   🤖 Modelo: cohere.rerank-v3-5:0")

        # Etapa 3: Documentos recuperados
        print("\n3️⃣ DOCUMENTOS FINAIS")
        print()
        for i, (score, doc) in enumerate(docs_finais, 1):
            emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
            print(f"{emoji} {i}. [Relevância: {score:.4f}]")
            print(f"      {doc}")
            print()

        # Etapa 4: Gera resposta com LLM
        if gerar_resposta_llm:
            print("4️⃣ GERANDO RESPOSTA COM LLM")
            print("   🤖 Modelo: anthropic.claude-3-sonnet-20240229-v1:0")
            print("   📝 Processando...")

            resposta = self.gerar_resposta(pergunta, docs_finais)

            print("\n" + "=" * 80)
            print("🤖 RESPOSTA GERADA PELA IA")
            print("=" * 80)
            print()
            print(resposta)
            print()
            print("=" * 80)

            return docs_finais, resposta

        return docs_finais


def exemplo_rag_aws():
    """Exemplo RAG com perguntas sobre AWS"""

    print("\n" + "=" * 80)
    print("EXEMPLO: RAG COM DOCUMENTAÇÃO AWS")
    print("=" * 80)

    # Base de conhecimento (simulando documentação)
    documentos = [
        # Sobre Lambda
        "AWS Lambda executa código sem provisionar ou gerenciar servidores. Você paga apenas pelo tempo de computação consumido.",
        "Lambda suporta várias linguagens: Python, Node.js, Java, Go, Ruby, .NET Core e custom runtimes.",
        "Lambda pode ser acionado por eventos de mais de 200 serviços AWS e aplicações SaaS.",

        # Sobre Bedrock
        "Amazon Bedrock é um serviço gerenciado que oferece modelos de IA generativa através de uma API.",
        "Bedrock oferece modelos de texto, chat, embeddings e imagem de providers como Amazon, Anthropic, Cohere e Meta.",
        "Com Bedrock você pode fazer fine-tuning de modelos com seus próprios dados de forma privada e segura.",

        # Sobre API Gateway
        "Amazon API Gateway é um serviço para criar, publicar e gerenciar APIs REST e WebSocket.",
        "API Gateway suporta autenticação via IAM, Cognito User Pools e Lambda authorizers.",
        "API Gateway pode usar cache para reduzir latência e número de chamadas ao backend.",

        # Sobre DynamoDB
        "Amazon DynamoDB é um banco NoSQL totalmente gerenciado com performance de milissegundos.",
        "DynamoDB escala automaticamente para suportar milhões de requisições por segundo.",
        "DynamoDB oferece backup automático, restauração point-in-time e tabelas globais.",

        # Sobre S3
        "Amazon S3 oferece armazenamento de objetos escalável com 99.999999999% de durabilidade.",
        "S3 suporta versionamento, lifecycle policies e diferentes classes de armazenamento.",
        "S3 pode hospedar sites estáticos e servir como data lake para analytics.",

        # Outros serviços
        "Amazon CloudWatch monitora recursos AWS em tempo real e pode acionar alarmes.",
        "AWS Step Functions coordena múltiplos serviços AWS em workflows serverless.",
        "Amazon EventBridge conecta aplicações usando eventos de serviços AWS e SaaS.",
        "AWS X-Ray ajuda a analisar e debugar aplicações distribuídas.",
        "Amazon Cognito gerencia autenticação e autorização de usuários para aplicações web e mobile."
    ]

    # Exibe base de conhecimento
    print(f"\n📚 BASE DE CONHECIMENTO: {len(documentos)} documentos")
    print("=" * 80)
    for i, doc in enumerate(documentos, 1):
        print(f"{i:2}. {doc}")
    print("=" * 80)

    # Perguntas de teste
    perguntas = [
        "Como funciona o AWS Lambda?",
        "Quais opções de autenticação existem no API Gateway?",
        "O que é Amazon Bedrock e para que serve?"
    ]

    # Cria pipeline
    pipeline = PipelineRAGSimples()

    # Testa cada pergunta
    for i, pergunta in enumerate(perguntas, 1):
        print(f"\n{'=' * 80}")
        print(f"PERGUNTA {i}: {pergunta}")
        print(f"{'=' * 80}")

        resultado = pipeline.pipeline_completo(
            pergunta=pergunta,
            documentos=documentos,
            gerar_resposta_llm=True
        )

        # Desempacota resultado
        if isinstance(resultado, tuple):
            docs_finais, resposta = resultado
            print("\n💡 RESUMO DO PIPELINE:")
            print(f"   ✅ Documentos recuperados: {len(docs_finais)}")
            print(f"   ✅ Resposta gerada com sucesso pelo LLM")
        else:
            docs_finais = resultado
            print("\n💡 CONCLUSÃO:")
            print(f"   Pipeline recuperou {len(docs_finais)} documentos altamente relevantes")

        if i < len(perguntas):
            print("\n" + "-" * 80)
            input("Pressione ENTER para próxima pergunta...")


def exemplo_comparacao_metodos():
    """Compara diferentes estratégias de busca"""

    print("\n" + "=" * 80)
    print("COMPARAÇÃO: DIFERENTES ESTRATÉGIAS DE BUSCA")
    print("=" * 80)

    documentos = [
        "Python é uma linguagem de programação de alto nível",
        "Machine Learning permite que computadores aprendam com dados",
        "Deep Learning usa redes neurais profundas",
        "JavaScript é usado para desenvolvimento web frontend",
        "TensorFlow é um framework para Machine Learning",
        "React é uma biblioteca JavaScript para interfaces",
        "PyTorch é popular para pesquisa em Deep Learning",
        "Vue.js é um framework JavaScript progressivo"
    ]

    # Exibe base de conhecimento
    print(f"\n📚 BASE DE CONHECIMENTO: {len(documentos)} documentos")
    print("=" * 80)
    for i, doc in enumerate(documentos, 1):
        print(f"{i}. {doc}")
    print("=" * 80)

    pergunta = "Quais ferramentas existem para inteligência artificial?"

    print(f"\n❓ Pergunta: '{pergunta}'")

    pipeline = PipelineRAGSimples()

    # Método 1: Apenas Embeddings
    print("\n" + "=" * 80)
    print("MÉTODO 1: APENAS EMBEDDINGS (sem rerank)")
    print("=" * 80)

    resultados_embedding = pipeline.buscar_documentos(pergunta, documentos, top_k=3)

    print("\n📊 Top 3:")
    for i, (idx, score, doc) in enumerate(resultados_embedding, 1):
        print(f"   {i}. [{score:.4f}] {doc}")
    print("\n🤖 Modelo: amazon.titan-embed-text-v2:0 (256 dimensões)")

    # Método 2: Embeddings + Rerank
    print("\n" + "=" * 80)
    print("MÉTODO 2: EMBEDDINGS + RERANK (pipeline completo)")
    print("=" * 80)

    docs_top10 = pipeline.buscar_documentos(pergunta, documentos, top_k=len(documentos))
    docs_para_rerank = [doc for _, _, doc in docs_top10[:6]]
    resultados_rerank = pipeline.reranquear(pergunta, docs_para_rerank, top_n=3)

    print("\n📊 Top 3:")
    for i, (score, doc) in enumerate(resultados_rerank, 1):
        print(f"   {i}. [{score:.4f}] {doc}")
    print("\n🤖 Modelos usados:")
    print("   - Embedding: amazon.titan-embed-text-v2:0 (256 dimensões)")
    print("   - Rerank: cohere.rerank-v3-5:0")

    # Análise
    print("\n" + "=" * 80)
    print("📈 ANÁLISE")
    print("=" * 80)
    print("""
    MÉTODO 1 (Apenas Embeddings):
    ✓ Rápido
    ✓ Bom para recuperar candidatos
    ✗ Pode misturar tópicos similares

    MÉTODO 2 (Embeddings + Rerank):
    ✓ Mais preciso
    ✓ Melhor entendimento de contexto
    ✓ Ideal para RAG
    ✗ Usa duas chamadas ao Bedrock

    💡 RECOMENDAÇÃO:
    Use Embeddings + Rerank para aplicações em produção
    onde precisão é importante (chatbots, Q&A, busca)
    """)


def main():
    """Executa exemplos"""

    # Validação
    print("Validando credenciais AWS...\n")
    if not validar_antes_de_executar(
        region_name="us-east-1",
        modelos=[
            "amazon.titan-embed-text-v2:0",
            "cohere.rerank-v3-5:0",
            "anthropic.claude-3-sonnet-20240229-v1:0"
        ]
    ):
        print("\n❌ Configure suas credenciais AWS antes de continuar.")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("PIPELINE RAG COMPLETO - AMAZON BEDROCK")
    print("=" * 80)
    print("\nRegião: us-east-1")
    print("Modelos: Titan Embeddings V2 + Cohere Rerank 3.5 + Claude 3 Sonnet")

    try:
        # Menu
        print("\n" + "=" * 80)
        print("ESCOLHA UM EXEMPLO:")
        print("=" * 80)
        print("\n1. RAG com Documentação AWS (3 perguntas)")
        print("2. Comparação de Métodos (Embeddings vs RAG)")
        print("3. Executar ambos")

        escolha = input("\nDigite 1, 2 ou 3: ").strip()

        if escolha == "1":
            exemplo_rag_aws()
        elif escolha == "2":
            exemplo_comparacao_metodos()
        elif escolha == "3":
            exemplo_rag_aws()
            print("\n\n")
            input("Pressione ENTER para segunda parte...")
            exemplo_comparacao_metodos()
        else:
            print("Opção inválida. Executando exemplo 1...")
            exemplo_rag_aws()

    except KeyboardInterrupt:
        print("\n\n❌ Interrompido pelo usuário.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Erro: {e}")
        print("\nVerifique se os modelos estão habilitados:")
        print("python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
