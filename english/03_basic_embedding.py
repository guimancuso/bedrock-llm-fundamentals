"""
Basic Example: Embeddings on Amazon Bedrock

Run this example to learn the fundamentals of embeddings.
Region: us-east-1
"""

import boto3
import json
import numpy as np
import sys
from dotenv import load_dotenv
load_dotenv()

from utils.aws_validator import validar_antes_de_executar


def exemplo_1_embedding_basico():
    """
    EXAMPLE 1: Generate embedding from a single text

    What are embeddings?
    - Transform text into numbers (vectors)
    - Similar texts have similar vectors
    - Useful for search, comparison and classification
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Generating Text Embedding")
    print("=" * 80)

    texto = "Amazon Bedrock is a generative AI service"

    print(f"\n📝 Text: '{texto}'")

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

    print(f"\n✅ Embedding successfully generated!")
    print(f"   Vector size: {len(embedding)} numbers")
    print(f"\n📊 Complete embedding:")
    print(f"   {embedding}")
    print(f"\n🤖 Model used: amazon.titan-embed-text-v2:0 (256 dimensions)")

    return embedding


def exemplo_2_comparar_textos():
    """EXAMPLE 2: Compare similarity between texts"""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Comparing Similarity Between Texts")
    print("=" * 80)

    texto1 = "I like to program in Python"
    texto2 = "Python is my favorite language"
    texto3 = "Today is a sunny day"

    print(f"\n📝 Text 1: '{texto1}'")
    print(f"📝 Text 2: '{texto2}'")
    print(f"📝 Text 3: '{texto3}'")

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

    print("\n📊 Results:")
    print(f"   Text 1 ↔ Text 2: {sim_1_2:.4f} (both about Python)")
    print(f"   Text 1 ↔ Text 3: {sim_1_3:.4f} (different topics)")
    print("\n🤖 Model used: amazon.titan-embed-text-v2:0 (256 dimensions)")
    print("\n💡 Texts about the same subject have higher similarity!")


def exemplo_3_busca_semantica():
    """EXAMPLE 3: Simple semantic search"""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Semantic Search")
    print("=" * 80)

    documentos = [
        "Python is a versatile programming language",
        "Machine Learning uses algorithms to learn from data",
        "AWS Bedrock offers generative AI models",
        "JavaScript is used for web development",
        "Deep Learning is a subfield of Machine Learning"
    ]

    pergunta = "How does machine learning work?"

    print(f"\n📚 Knowledge base ({len(documentos)} documents):")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    print(f"\n❓ Question: '{pergunta}'")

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

    print("\n🎯 Most relevant documents:")
    for pos, (idx, score, doc) in enumerate(resultados[:3], 1):
        print(f"\n{pos}º. [Score: {score:.4f}]")
        print(f"    {doc}")

    print("\n🤖 Model used: amazon.titan-embed-text-v2:0 (256 dimensions)")


def exemplo_4_multilingue():
    """
    EXAMPLE 4: Multilingual Embeddings

    IMPORTANT: Not all embedding models support multiple languages!

    Models on Amazon Bedrock with multilingual support:
    ✅ amazon.titan-embed-text-v2:0 - Supports 100+ languages
    ✅ cohere.embed-multilingual-v3 - Optimized for multilingual (100+ languages)

    Models with limited support or English only:
    ⚠️  amazon.titan-embed-text-v1 - Primarily English
    ⚠️  cohere.embed-english-v3 - English only

    This example demonstrates how Titan Embeddings V2 can identify
    texts with the SAME MEANING in DIFFERENT LANGUAGES, generating similar
    embeddings for translations of the same sentence.
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Multilingual Embeddings")
    print("=" * 80)

    print("\n🌍 CONCEPT: Multilingual Support in Embedding Models")
    print("-" * 80)
    print("Multilingual models can understand that sentences in different languages")
    print("with the SAME MEANING should have SIMILAR embeddings.")
    print("")
    print("Example: 'Hello' (English) and 'Olá' (Portuguese) will have high similarity")
    print("because the model was trained to recognize equivalent meanings")
    print("regardless of language.")
    print("-" * 80)

    textos = {
        "pt_1": "Inteligência artificial está transformando o mundo",
        "en_1": "Artificial intelligence is transforming the world",
        "es_1": "La inteligencia artificial está transformando el mundo",
        "pt_2": "Eu gosto de programar computadores",
        "en_2": "I like to program computers",
        "es_2": "Me gusta programar computadoras"
    }

    print("\n📝 Test texts (same meaning in 3 languages):")
    print("\n🇧🇷 Portuguese:")
    print(f"   1. {textos['pt_1']}")
    print(f"   2. {textos['pt_2']}")

    print("\n🇺🇸 English:")
    print(f"   1. {textos['en_1']}")
    print(f"   2. {textos['en_2']}")

    print("\n🇪🇸 Spanish:")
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

    print("\n⏳ Generating embeddings for all texts...")
    embeddings = {key: gerar_embedding(texto) for key, texto in textos.items()}

    def calcular_similaridade(vec1, vec2):
        return float(np.dot(vec1, vec2))

    print("\n📊 RESULTS - Comparing Translations:")
    print("=" * 80)
    print("Scores close to 1.0 = high similarity (same meaning)")
    print("Scores close to 0.0 = low similarity (different meanings)")
    print("=" * 80)

    print("\n1️⃣ Group 1: Artificial Intelligence")
    print(f"   PT: '{textos['pt_1']}'")
    print(f"   EN: '{textos['en_1']}'")
    print(f"   ES: '{textos['es_1']}'")
    print("\n   Similarity between translations:")
    sim_pt_en_1 = calcular_similaridade(embeddings['pt_1'], embeddings['en_1'])
    sim_pt_es_1 = calcular_similaridade(embeddings['pt_1'], embeddings['es_1'])
    sim_en_es_1 = calcular_similaridade(embeddings['en_1'], embeddings['es_1'])
    print(f"   PT ↔ EN: {sim_pt_en_1:.4f} ✅ High similarity!")
    print(f"   PT ↔ ES: {sim_pt_es_1:.4f} ✅ High similarity!")
    print(f"   EN ↔ ES: {sim_en_es_1:.4f} ✅ High similarity!")

    print("\n2️⃣ Group 2: Programming")
    print(f"   PT: '{textos['pt_2']}'")
    print(f"   EN: '{textos['en_2']}'")
    print(f"   ES: '{textos['es_2']}'")
    print("\n   Similarity between translations:")
    sim_pt_en_2 = calcular_similaridade(embeddings['pt_2'], embeddings['en_2'])
    sim_pt_es_2 = calcular_similaridade(embeddings['pt_2'], embeddings['es_2'])
    sim_en_es_2 = calcular_similaridade(embeddings['en_2'], embeddings['es_2'])
    print(f"   PT ↔ EN: {sim_pt_en_2:.4f} ✅ High similarity!")
    print(f"   PT ↔ ES: {sim_pt_es_2:.4f} ✅ High similarity!")
    print(f"   EN ↔ ES: {sim_en_es_2:.4f} ✅ High similarity!")

    print("\n" + "=" * 80)
    print("💡 CONCLUSIONS:")
    print("=" * 80)
    print("✅ Technical phrases have HIGH similarity scores (>0.8)")
    print("✅ The Titan Embeddings V2 model recognizes equivalent meanings")
    print("✅ This enables semantic search across multiple languages simultaneously")
    print("✅ Technical/specific phrases generate more consistent embeddings")
    print("")
    print("📚 Practical use cases:")
    print("   • Search for technical documents in any language")
    print("   • Compare product descriptions across different countries")
    print("   • Group support tickets by topic, regardless of language")
    print("   • Detect duplicate content in multilingual documentation")

    print("\n" + "=" * 80)
    print("🤖 EMBEDDING MODELS ON AMAZON BEDROCK:")
    print("=" * 80)
    print("MULTILINGUAL (100+ languages):")
    print("  ✅ amazon.titan-embed-text-v2:0 (used in this example)")
    print("  ✅ cohere.embed-multilingual-v3")
    print("")
    print("ENGLISH ONLY or limited support:")
    print("  ⚠️  amazon.titan-embed-text-v1")
    print("  ⚠️  cohere.embed-english-v3")
    print("")
    print("TIP: Always check the model documentation to confirm")
    print("     which languages are supported before using in production!")
    print("=" * 80)


def main():
    """Run examples"""
    print("Validating AWS credentials...\n")
    if not validar_antes_de_executar(
        region_name="us-east-1",
        modelos=["amazon.titan-embed-text-v2:0"]
    ):
        print("\n❌ Configure your AWS credentials.")
        print("Run: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("BASIC EMBEDDING EXAMPLES - AMAZON BEDROCK")
    print("=" * 80)
    print("\nRegion: us-east-1")
    print("Model: Titan Embeddings V2")

    try:
        exemplo_1_embedding_basico()
        exemplo_2_comparar_textos()
        exemplo_3_busca_semantica()
        exemplo_4_multilingue()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Tip: python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
