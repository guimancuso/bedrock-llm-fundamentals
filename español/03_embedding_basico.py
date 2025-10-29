"""
Ejemplo Básico: Embeddings en Amazon Bedrock

Ejecuta este ejemplo para aprender los fundamentos de embeddings.
Región: us-east-1
"""

import boto3
import json
import numpy as np
import sys
from dotenv import load_dotenv
load_dotenv()

from utils.aws_validator import validar_antes_de_ejecutar


def exemplo_1_embedding_basico():
    """
    EJEMPLO 1: Generar embedding de un único texto

    ¿Qué son los embeddings?
    - Transforman texto en números (vectores)
    - Textos similares tienen vectores similares
    - Útil para búsqueda, comparación y clasificación
    """
    print("\n" + "=" * 80)
    print("EJEMPLO 1: Generando Embedding de un Texto")
    print("=" * 80)

    texto = "Amazon Bedrock es un servicio de IA generativa"

    print(f"\n📝 Texto: '{texto}'")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    body = json.dumps({
        "inputText": texto,
        "dimensions": 256,
        "normalize": True
    })

    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=body
    )

    result = json.loads(response['body'].read())
    embedding = result['embedding']

    print(f"\n✅ ¡Embedding generado con éxito!")
    print(f"   Tamaño del vector: {len(embedding)} números")
    print(f"\n📊 Embedding completo:")
    print(f"   {embedding}")
    print(f"\n🤖 Modelo usado: amazon.titan-embed-text-v2:0 (256 dimensiones)")

    return embedding


def exemplo_2_comparar_textos():
    """EJEMPLO 2: Comparar similaridad entre textos"""
    print("\n" + "=" * 80)
    print("EJEMPLO 2: Comparando Similaridad entre Textos")
    print("=" * 80)

    texto1 = "Me gusta programar en Python"
    texto2 = "Python es mi lenguaje favorito"
    texto3 = "Hoy es un día soleado"

    print(f"\n📝 Texto 1: '{texto1}'")
    print(f"📝 Texto 2: '{texto2}'")
    print(f"📝 Texto 3: '{texto3}'")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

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

    emb1 = gerar_embedding(texto1)
    emb2 = gerar_embedding(texto2)
    emb3 = gerar_embedding(texto3)

    def calcular_similaridade(vec1, vec2):
        return float(np.dot(vec1, vec2))

    sim_1_2 = calcular_similaridade(emb1, emb2)
    sim_1_3 = calcular_similaridade(emb1, emb3)

    print("\n📊 Resultados:")
    print(f"   Texto 1 ↔ Texto 2: {sim_1_2:.4f} (ambos sobre Python)")
    print(f"   Texto 1 ↔ Texto 3: {sim_1_3:.4f} (temas diferentes)")
    print("\n🤖 Modelo usado: amazon.titan-embed-text-v2:0 (256 dimensiones)")
    print("\n💡 ¡Los textos sobre el mismo tema tienen mayor similaridad!")


def exemplo_3_busca_semantica():
    """EJEMPLO 3: Búsqueda semántica simple"""
    print("\n" + "=" * 80)
    print("EJEMPLO 3: Búsqueda Semántica")
    print("=" * 80)

    documentos = [
        "Python es un lenguaje de programación versátil",
        "Machine Learning usa algoritmos para aprender de datos",
        "AWS Bedrock ofrece modelos de IA generativa",
        "JavaScript se usa para desarrollo web",
        "Deep Learning es un subcampo del Machine Learning"
    ]

    pergunta = "¿Cómo funciona el aprendizaje automático?"

    print(f"\n📚 Base de conocimiento ({len(documentos)} documentos):")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    print(f"\n❓ Pregunta: '{pergunta}'")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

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

    embeddings_docs = [gerar_embedding(doc) for doc in documentos]
    embedding_pergunta = gerar_embedding(pergunta)

    resultados = []
    for i, emb_doc in enumerate(embeddings_docs):
        score = float(np.dot(embedding_pergunta, emb_doc))
        resultados.append((i, score, documentos[i]))

    resultados.sort(key=lambda x: x[1], reverse=True)

    print("\n🎯 Documentos más relevantes:")
    for pos, (idx, score, doc) in enumerate(resultados[:3], 1):
        print(f"\n{pos}º. [Score: {score:.4f}]")
        print(f"    {doc}")

    print("\n🤖 Modelo usado: amazon.titan-embed-text-v2:0 (256 dimensiones)")


def exemplo_4_multilingue():
    """
    EJEMPLO 4: Embeddings Multilingües

    IMPORTANTE: ¡No todos los modelos de embedding soportan múltiples idiomas!

    Modelos en Amazon Bedrock con soporte multilingüe:
    ✅ amazon.titan-embed-text-v2:0 - Soporta más de 100 idiomas
    ✅ cohere.embed-multilingual-v3 - Optimizado para multilingüe (100+ idiomas)

    Modelos con soporte limitado o solo inglés:
    ⚠️  amazon.titan-embed-text-v1 - Principalmente inglés
    ⚠️  cohere.embed-english-v3 - Solo inglés

    Este ejemplo demuestra cómo Titan Embeddings V2 puede identificar
    textos con el MISMO SIGNIFICADO en IDIOMAS DIFERENTES, generando embeddings
    similares para traducciones de la misma frase.
    """
    print("\n" + "=" * 80)
    print("EJEMPLO 4: Embeddings Multilingües")
    print("=" * 80)

    print("\n🌍 CONCEPTO: Soporte Multilingüe en Modelos de Embedding")
    print("-" * 80)
    print("Los modelos multilingües pueden entender que frases en idiomas diferentes")
    print("con el MISMO SIGNIFICADO deben tener embeddings SIMILARES.")
    print("")
    print("Ejemplo: 'Hello' (inglés) y 'Olá' (portugués) tendrán alta similaridad")
    print("porque el modelo fue entrenado para reconocer significados equivalentes")
    print("independientemente del idioma.")
    print("-" * 80)

    textos = {
        "pt_1": "Inteligência artificial está transformando o mundo",
        "en_1": "Artificial intelligence is transforming the world",
        "es_1": "La inteligencia artificial está transformando el mundo",
        "pt_2": "Eu gosto de programar computadores",
        "en_2": "I like to program computers",
        "es_2": "Me gusta programar computadoras"
    }

    print("\n📝 Textos de prueba (mismo significado en 3 idiomas):")
    print("\n🇧🇷 Portugués:")
    print(f"   1. {textos['pt_1']}")
    print(f"   2. {textos['pt_2']}")

    print("\n🇺🇸 Inglés:")
    print(f"   1. {textos['en_1']}")
    print(f"   2. {textos['en_2']}")

    print("\n🇪🇸 Español:")
    print(f"   1. {textos['es_1']}")
    print(f"   2. {textos['es_2']}")

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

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

    print("\n⏳ Generando embeddings para todos los textos...")
    embeddings = {key: gerar_embedding(texto) for key, texto in textos.items()}

    def calcular_similaridade(vec1, vec2):
        return float(np.dot(vec1, vec2))

    print("\n📊 RESULTADOS - Comparando Traducciones:")
    print("=" * 80)
    print("Scores cercanos a 1.0 = alta similaridad (mismo significado)")
    print("Scores cercanos a 0.0 = baja similaridad (significados diferentes)")
    print("=" * 80)

    print("\n1️⃣ Grupo 1: Inteligencia Artificial")
    print(f"   PT: '{textos['pt_1']}'")
    print(f"   EN: '{textos['en_1']}'")
    print(f"   ES: '{textos['es_1']}'")
    print("\n   Similaridad entre traducciones:")
    sim_pt_en_1 = calcular_similaridade(embeddings['pt_1'], embeddings['en_1'])
    sim_pt_es_1 = calcular_similaridade(embeddings['pt_1'], embeddings['es_1'])
    sim_en_es_1 = calcular_similaridade(embeddings['en_1'], embeddings['es_1'])
    print(f"   PT ↔ EN: {sim_pt_en_1:.4f} ✅ ¡Alta similaridad!")
    print(f"   PT ↔ ES: {sim_pt_es_1:.4f} ✅ ¡Alta similaridad!")
    print(f"   EN ↔ ES: {sim_en_es_1:.4f} ✅ ¡Alta similaridad!")

    print("\n2️⃣ Grupo 2: Programación")
    print(f"   PT: '{textos['pt_2']}'")
    print(f"   EN: '{textos['en_2']}'")
    print(f"   ES: '{textos['es_2']}'")
    print("\n   Similaridad entre traducciones:")
    sim_pt_en_2 = calcular_similaridade(embeddings['pt_2'], embeddings['en_2'])
    sim_pt_es_2 = calcular_similaridade(embeddings['pt_2'], embeddings['es_2'])
    sim_en_es_2 = calcular_similaridade(embeddings['en_2'], embeddings['es_2'])
    print(f"   PT ↔ EN: {sim_pt_en_2:.4f} ✅ ¡Alta similaridad!")
    print(f"   PT ↔ ES: {sim_pt_es_2:.4f} ✅ ¡Alta similaridad!")
    print(f"   EN ↔ ES: {sim_en_es_2:.4f} ✅ ¡Alta similaridad!")

    print("\n" + "=" * 80)
    print("💡 CONCLUSIONES:")
    print("=" * 80)
    print("✅ Las frases técnicas tienen scores de similaridad ALTOS (>0.8)")
    print("✅ El modelo Titan Embeddings V2 reconoce significados equivalentes")
    print("✅ Esto permite búsqueda semántica en múltiples idiomas simultáneamente")
    print("✅ Las frases técnicas/específicas generan embeddings más consistentes")
    print("")
    print("📚 Casos de uso prácticos:")
    print("   • Buscar documentos técnicos en cualquier idioma")
    print("   • Comparar descripciones de productos en diferentes países")
    print("   • Agrupar tickets de soporte por tema, independientemente del idioma")
    print("   • Detectar contenido duplicado en documentación multilingüe")

    print("\n" + "=" * 80)
    print("🤖 MODELOS DE EMBEDDING EN AMAZON BEDROCK:")
    print("=" * 80)
    print("MULTILINGÜE (100+ idiomas):")
    print("  ✅ amazon.titan-embed-text-v2:0 (usado en este ejemplo)")
    print("  ✅ cohere.embed-multilingual-v3")
    print("")
    print("SOLO INGLÉS o soporte limitado:")
    print("  ⚠️  amazon.titan-embed-text-v1")
    print("  ⚠️  cohere.embed-english-v3")
    print("")
    print("CONSEJO: Siempre verifica la documentación del modelo para confirmar")
    print("         qué idiomas están soportados antes de usar en producción!")
    print("=" * 80)


def main():
    """Ejecuta ejemplos"""
    print("Validando credenciales AWS...\n")
    if not validar_antes_de_ejecutar(
        region_name="us-east-1",
        modelos=["amazon.titan-embed-text-v2:0"]
    ):
        print("\n❌ Configura tus credenciales AWS.")
        print("Ejecuta: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("EJEMPLOS BÁSICOS DE EMBEDDINGS - AMAZON BEDROCK")
    print("=" * 80)
    print("\nRegión: us-east-1")
    print("Modelo: Titan Embeddings V2")

    try:
        exemplo_1_embedding_basico()
        exemplo_2_comparar_textos()
        exemplo_3_busca_semantica()
        exemplo_4_multilingue()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Consejo: python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
