"""
Ejemplo Completo: Pipeline RAG Simple

RAG = Retrieval Augmented Generation
Pipeline completo y claro de búsqueda semántica con embeddings + rerank
"""

import boto3
import json
import numpy as np
import sys
from dotenv import load_dotenv

load_dotenv()

from utils.aws_validator import validar_antes_de_ejecutar


class PipelineRAGSimples:
    """Pipeline RAG simplificado y claro"""

    def __init__(self):
        """Inicializa clientes Bedrock"""
        self.bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    def gerar_embedding(self, texto):
        """Genera embedding de un texto"""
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
        Busca documentos por similitud

        Args:
            pergunta: Pregunta del usuario
            documentos: Lista de documentos
            top_k: Cuántos documentos retornar

        Returns:
            Lista de (índice, score, documento)
        """
        print(f"   📊 Generando embedding de la pregunta...")
        emb_pergunta = self.gerar_embedding(pergunta)

        print(f"   📊 Generando embeddings de {len(documentos)} documentos...")
        embs_docs = [self.gerar_embedding(doc) for doc in documentos]

        print(f"   📊 Calculando similitudes...")
        resultados = []
        for i, emb_doc in enumerate(embs_docs):
            score = float(np.dot(emb_pergunta, emb_doc))
            resultados.append((i, score, documentos[i]))

        # Ordena por similitud
        resultados.sort(key=lambda x: x[1], reverse=True)

        return resultados[:top_k]

    def reranquear(self, pergunta, documentos, top_n=3):
        """
        Rerank documentos para mejor precisión

        Args:
            pergunta: Pregunta del usuario
            documentos: Lista de documentos ya filtrados
            top_n: Cuántos documentos retornar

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
        Genera respuesta usando LLM con documentos recuperados

        Args:
            pergunta: Pregunta del usuario
            documentos_relevantes: Lista de (score, documento) del rerank

        Returns:
            Respuesta generada por el LLM
        """
        # Prepara contexto con los documentos
        contexto = "\n\n".join([
            f"Documento {i+1}:\n{doc}"
            for i, (score, doc) in enumerate(documentos_relevantes)
        ])

        # Construye el prompt
        prompt = f"""Eres un asistente especializado que responde preguntas basándose en los documentos proporcionados.

DOCUMENTOS DE REFERENCIA:
{contexto}

PREGUNTA DEL USUARIO:
{pergunta}

INSTRUCCIONES:
- Responde la pregunta usando ÚNICAMENTE la información de los documentos anteriores
- Sé claro, objetivo y preciso
- Si la respuesta no está en los documentos, di que no tienes información suficiente
- No inventes información que no está en los documentos

RESPUESTA:"""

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

        # Llama al modelo
        response = self.bedrock.invoke_model(
            modelId="anthropic.claude-3-sonnet-20240229-v1:0",
            body=body
        )

        # Extrae la respuesta
        response_body = json.loads(response['body'].read())
        return response_body['content'][0]['text']

    def pipeline_completo(self, pergunta, documentos, gerar_resposta_llm=True):
        """
        Pipeline RAG completo

        Etapas:
        1. Búsqueda por embeddings (recupera top 10)
        2. Rerank (selecciona top 3 más relevantes)
        3. Genera respuesta con LLM usando documentos recuperados

        Args:
            pergunta: Pregunta del usuario
            documentos: Base de conocimiento
            gerar_resposta_llm: Si True, genera respuesta con LLM

        Returns:
            Tupla (documentos_finais, resposta_llm) o solo documentos_finais
        """
        print("\n" + "=" * 80)
        print("🔄 EJECUTANDO PIPELINE RAG")
        print("=" * 80)

        # Etapa 1: Búsqueda por similitud
        print("\n1️⃣ BÚSQUEDA POR EMBEDDINGS")
        print("   Objetivo: Recuperar documentos candidatos (recall alto)")

        docs_candidatos = self.buscar_documentos(
            pergunta=pergunta,
            documentos=documentos,
            top_k=10
        )

        print(f"   ✅ Recuperados: {len(docs_candidatos)} documentos")
        print(f"   🤖 Modelo: amazon.titan-embed-text-v2:0 (256 dimensiones)")

        # Etapa 2: Rerank
        print("\n2️⃣ RERANK")
        print("   Objetivo: Seleccionar los más relevantes (precisión alta)")

        docs_para_rerank = [doc for _, _, doc in docs_candidatos]
        docs_finais = self.reranquear(
            pergunta=pergunta,
            documentos=docs_para_rerank,
            top_n=3
        )

        print(f"   ✅ Seleccionados: {len(docs_finais)} documentos finales")
        print(f"   🤖 Modelo: cohere.rerank-v3-5:0")

        # Etapa 3: Documentos recuperados
        print("\n3️⃣ DOCUMENTOS FINALES")
        print()
        for i, (score, doc) in enumerate(docs_finais, 1):
            emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
            print(f"{emoji} {i}. [Relevancia: {score:.4f}]")
            print(f"      {doc}")
            print()

        # Etapa 4: Genera respuesta con LLM
        if gerar_resposta_llm:
            print("4️⃣ GENERANDO RESPUESTA CON LLM")
            print("   🤖 Modelo: anthropic.claude-3-sonnet-20240229-v1:0")
            print("   📝 Procesando...")

            resposta = self.gerar_resposta(pergunta, docs_finais)

            print("\n" + "=" * 80)
            print("🤖 RESPUESTA GENERADA POR LA IA")
            print("=" * 80)
            print()
            print(resposta)
            print()
            print("=" * 80)

            return docs_finais, resposta

        return docs_finais


def exemplo_rag_aws():
    """Ejemplo RAG con preguntas sobre AWS"""

    print("\n" + "=" * 80)
    print("EJEMPLO: RAG CON DOCUMENTACIÓN AWS")
    print("=" * 80)

    # Base de conocimiento (simulando documentación)
    documentos = [
        # Sobre Lambda
        "AWS Lambda ejecuta código sin aprovisionar o administrar servidores. Solo pagas por el tiempo de cómputo consumido.",
        "Lambda soporta varios lenguajes: Python, Node.js, Java, Go, Ruby, .NET Core y custom runtimes.",
        "Lambda puede ser activado por eventos de más de 200 servicios AWS y aplicaciones SaaS.",

        # Sobre Bedrock
        "Amazon Bedrock es un servicio administrado que ofrece modelos de IA generativa a través de una API.",
        "Bedrock ofrece modelos de texto, chat, embeddings e imagen de proveedores como Amazon, Anthropic, Cohere y Meta.",
        "Con Bedrock puedes hacer fine-tuning de modelos con tus propios datos de forma privada y segura.",

        # Sobre API Gateway
        "Amazon API Gateway es un servicio para crear, publicar y administrar APIs REST y WebSocket.",
        "API Gateway soporta autenticación vía IAM, Cognito User Pools y Lambda authorizers.",
        "API Gateway puede usar caché para reducir latencia y número de llamadas al backend.",

        # Sobre DynamoDB
        "Amazon DynamoDB es una base de datos NoSQL totalmente administrada con rendimiento de milisegundos.",
        "DynamoDB escala automáticamente para soportar millones de solicitudes por segundo.",
        "DynamoDB ofrece respaldo automático, restauración point-in-time y tablas globales.",

        # Sobre S3
        "Amazon S3 ofrece almacenamiento de objetos escalable con 99.999999999% de durabilidad.",
        "S3 soporta versionado, lifecycle policies y diferentes clases de almacenamiento.",
        "S3 puede alojar sitios estáticos y servir como data lake para analytics.",

        # Otros servicios
        "Amazon CloudWatch monitorea recursos AWS en tiempo real y puede activar alarmas.",
        "AWS Step Functions coordina múltiples servicios AWS en workflows serverless.",
        "Amazon EventBridge conecta aplicaciones usando eventos de servicios AWS y SaaS.",
        "AWS X-Ray ayuda a analizar y depurar aplicaciones distribuidas.",
        "Amazon Cognito administra autenticación y autorización de usuarios para aplicaciones web y móviles."
    ]

    # Muestra base de conocimiento
    print(f"\n📚 BASE DE CONOCIMIENTO: {len(documentos)} documentos")
    print("=" * 80)
    for i, doc in enumerate(documentos, 1):
        print(f"{i:2}. {doc}")
    print("=" * 80)

    # Preguntas de prueba
    perguntas = [
        "¿Cómo funciona AWS Lambda?",
        "¿Qué opciones de autenticación existen en API Gateway?",
        "¿Qué es Amazon Bedrock y para qué sirve?"
    ]

    # Crea pipeline
    pipeline = PipelineRAGSimples()

    # Prueba cada pregunta
    for i, pergunta in enumerate(perguntas, 1):
        print(f"\n{'=' * 80}")
        print(f"PREGUNTA {i}: {pergunta}")
        print(f"{'=' * 80}")

        resultado = pipeline.pipeline_completo(
            pergunta=pergunta,
            documentos=documentos,
            gerar_resposta_llm=True
        )

        # Desempaqueta resultado
        if isinstance(resultado, tuple):
            docs_finais, resposta = resultado
            print("\n💡 RESUMEN DEL PIPELINE:")
            print(f"   ✅ Documentos recuperados: {len(docs_finais)}")
            print(f"   ✅ Respuesta generada con éxito por el LLM")
        else:
            docs_finais = resultado
            print("\n💡 CONCLUSIÓN:")
            print(f"   Pipeline recuperó {len(docs_finais)} documentos altamente relevantes")

        if i < len(perguntas):
            print("\n" + "-" * 80)
            input("Presiona ENTER para la próxima pregunta...")


def exemplo_comparacao_metodos():
    """Compara diferentes estrategias de búsqueda"""

    print("\n" + "=" * 80)
    print("COMPARACIÓN: DIFERENTES ESTRATEGIAS DE BÚSQUEDA")
    print("=" * 80)

    documentos = [
        "Python es un lenguaje de programación de alto nivel",
        "Machine Learning permite que las computadoras aprendan de los datos",
        "Deep Learning usa redes neuronales profundas",
        "JavaScript se usa para desarrollo web frontend",
        "TensorFlow es un framework para Machine Learning",
        "React es una biblioteca JavaScript para interfaces",
        "PyTorch es popular para investigación en Deep Learning",
        "Vue.js es un framework JavaScript progresivo"
    ]

    # Muestra base de conocimiento
    print(f"\n📚 BASE DE CONOCIMIENTO: {len(documentos)} documentos")
    print("=" * 80)
    for i, doc in enumerate(documentos, 1):
        print(f"{i}. {doc}")
    print("=" * 80)

    pergunta = "¿Qué herramientas existen para inteligencia artificial?"

    print(f"\n❓ Pregunta: '{pergunta}'")

    pipeline = PipelineRAGSimples()

    # Método 1: Solo Embeddings
    print("\n" + "=" * 80)
    print("MÉTODO 1: SOLO EMBEDDINGS (sin rerank)")
    print("=" * 80)

    resultados_embedding = pipeline.buscar_documentos(pergunta, documentos, top_k=3)

    print("\n📊 Top 3:")
    for i, (idx, score, doc) in enumerate(resultados_embedding, 1):
        print(f"   {i}. [{score:.4f}] {doc}")
    print("\n🤖 Modelo: amazon.titan-embed-text-v2:0 (256 dimensiones)")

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
    print("   - Embedding: amazon.titan-embed-text-v2:0 (256 dimensiones)")
    print("   - Rerank: cohere.rerank-v3-5:0")

    # Análisis
    print("\n" + "=" * 80)
    print("📈 ANÁLISIS")
    print("=" * 80)
    print("""
    MÉTODO 1 (Solo Embeddings):
    ✓ Rápido
    ✓ Bueno para recuperar candidatos
    ✗ Puede mezclar temas similares

    MÉTODO 2 (Embeddings + Rerank):
    ✓ Más preciso
    ✓ Mejor comprensión de contexto
    ✓ Ideal para RAG
    ✗ Usa dos llamadas a Bedrock

    💡 RECOMENDACIÓN:
    Usa Embeddings + Rerank para aplicaciones en producción
    donde la precisión es importante (chatbots, Q&A, búsqueda)
    """)


def main():
    """Ejecuta ejemplos"""

    # Validación
    print("Validando credenciales AWS...\n")
    if not validar_antes_de_ejecutar(
        region_name="us-east-1",
        modelos=[
            "amazon.titan-embed-text-v2:0",
            "cohere.rerank-v3-5:0",
            "anthropic.claude-3-sonnet-20240229-v1:0"
        ]
    ):
        print("\n❌ Configura tus credenciales AWS antes de continuar.")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("PIPELINE RAG COMPLETO - AMAZON BEDROCK")
    print("=" * 80)
    print("\nRegión: us-east-1")
    print("Modelos: Titan Embeddings V2 + Cohere Rerank 3.5 + Claude 3 Sonnet")

    try:
        # Menú
        print("\n" + "=" * 80)
        print("ELIGE UN EJEMPLO:")
        print("=" * 80)
        print("\n1. RAG con Documentación AWS (3 preguntas)")
        print("2. Comparación de Métodos (Embeddings vs RAG)")
        print("3. Ejecutar ambos")

        escolha = input("\nDigita 1, 2 o 3: ").strip()

        if escolha == "1":
            exemplo_rag_aws()
        elif escolha == "2":
            exemplo_comparacao_metodos()
        elif escolha == "3":
            exemplo_rag_aws()
            print("\n\n")
            input("Presiona ENTER para la segunda parte...")
            exemplo_comparacao_metodos()
        else:
            print("Opción inválida. Ejecutando ejemplo 1...")
            exemplo_rag_aws()

    except KeyboardInterrupt:
        print("\n\n❌ Interrumpido por el usuario.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nVerifica si los modelos están habilitados:")
        print("python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
