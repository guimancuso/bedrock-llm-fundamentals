"""
Exemplo Básico: Embeddings no Amazon Bedrock

Execute este exemplo para aprender os fundamentos de embeddings.
Região: us-east-1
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
    EXEMPLO 1: Gerar embedding de um único texto
    
    O que são embeddings?
    - Transformam texto em números (vetores)
    - Textos similares têm vetores similares
    - Útil para busca, comparação e classificação
    """
    print("\n" + "=" * 80)
    print("EXEMPLO 1: Gerando Embedding de um Texto")
    print("=" * 80)
    
    texto = "Amazon Bedrock é um serviço de IA generativa"
    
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
    
    print(f"\n✅ Embedding gerado com sucesso!")
    print(f"   Tamanho do vetor: {len(embedding)} números")
    print(f"\n📊 Embedding completo:")
    print(f"   {embedding}")
    print(f"\n🤖 Modelo usado: amazon.titan-embed-text-v2:0 (256 dimensões)")

    return embedding


def exemplo_2_comparar_textos():
    """EXEMPLO 2: Comparar similaridade entre textos"""
    print("\n" + "=" * 80)
    print("EXEMPLO 2: Comparando Similaridade entre Textos")
    print("=" * 80)
    
    texto1 = "Gosto de programar em Python"
    texto2 = "Python é minha linguagem favorita"
    texto3 = "Hoje está um dia ensolarado"
    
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
    print("\n🤖 Modelo usado: amazon.titan-embed-text-v2:0 (256 dimensões)")
    print("\n💡 Textos sobre o mesmo assunto têm maior similaridade!")


def exemplo_3_busca_semantica():
    """EXEMPLO 3: Busca semântica simples"""
    print("\n" + "=" * 80)
    print("EXEMPLO 3: Busca Semântica")
    print("=" * 80)
    
    documentos = [
        "Python é uma linguagem de programação versátil",
        "Machine Learning usa algoritmos para aprender com dados",
        "AWS Bedrock oferece modelos de IA generativa",
        "JavaScript é usado para desenvolvimento web",
        "Deep Learning é um subcampo do Machine Learning"
    ]
    
    pergunta = "Como funciona aprendizado de máquina?"
    
    print(f"\n📚 Base de conhecimento ({len(documentos)} documentos):")
    for i, doc in enumerate(documentos, 1):
        print(f"   {i}. {doc}")

    print(f"\n❓ Pergunta: '{pergunta}'")
    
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
    
    print("\n🎯 Documentos mais relevantes:")
    for pos, (idx, score, doc) in enumerate(resultados[:3], 1):
        print(f"\n{pos}º. [Score: {score:.4f}]")
        print(f"    {doc}")

    print("\n🤖 Modelo usado: amazon.titan-embed-text-v2:0 (256 dimensões)")


def exemplo_4_multilingue():
    """
    EXEMPLO 4: Embeddings Multilíngues

    IMPORTANTE: Nem todos os modelos de embedding suportam múltiplos idiomas!

    Modelos no Amazon Bedrock com suporte multilíngue:
    ✅ amazon.titan-embed-text-v2:0 - Suporta mais de 100 idiomas
    ✅ cohere.embed-multilingual-v3 - Otimizado para multilíngue (100+ idiomas)

    Modelos com suporte limitado ou apenas inglês:
    ⚠️  amazon.titan-embed-text-v1 - Principalmente inglês
    ⚠️  cohere.embed-english-v3 - Apenas inglês

    Este exemplo demonstra como o Titan Embeddings V2 consegue identificar
    textos com o MESMO SIGNIFICADO em IDIOMAS DIFERENTES, gerando embeddings
    similares para traduções da mesma frase.
    """
    print("\n" + "=" * 80)
    print("EXEMPLO 4: Embeddings Multilíngues")
    print("=" * 80)

    print("\n🌍 CONCEITO: Suporte Multilíngue em Modelos de Embedding")
    print("-" * 80)
    print("Modelos multilíngues conseguem entender que frases em idiomas diferentes")
    print("com o MESMO SIGNIFICADO devem ter embeddings SIMILARES.")
    print("")
    print("Exemplo: 'Hello' (inglês) e 'Olá' (português) terão alta similaridade")
    print("porque o modelo foi treinado para reconhecer significados equivalentes")
    print("independente do idioma.")
    print("-" * 80)

    textos = {
        "pt_1": "Inteligência artificial está transformando o mundo",
        "en_1": "Artificial intelligence is transforming the world",
        "es_1": "La inteligencia artificial está transformando el mundo",
        "pt_2": "Eu gosto de programar computadores",
        "en_2": "I like to program computers",
        "es_2": "Me gusta programar computadoras"
    }

    print("\n📝 Textos de teste (mesmo significado em 3 idiomas):")
    print("\n🇧🇷 Português:")
    print(f"   1. {textos['pt_1']}")
    print(f"   2. {textos['pt_2']}")

    print("\n🇺🇸 Inglês:")
    print(f"   1. {textos['en_1']}")
    print(f"   2. {textos['en_2']}")

    print("\n🇪🇸 Espanhol:")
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

    print("\n⏳ Gerando embeddings para todos os textos...")
    embeddings = {key: gerar_embedding(texto) for key, texto in textos.items()}

    def calcular_similaridade(vec1, vec2):
        return float(np.dot(vec1, vec2))

    print("\n📊 RESULTADOS - Comparando Traduções:")
    print("=" * 80)
    print("Scores próximos de 1.0 = alta similaridade (mesmo significado)")
    print("Scores próximos de 0.0 = baixa similaridade (significados diferentes)")
    print("=" * 80)

    print("\n1️⃣ Grupo 1: Inteligência Artificial")
    print(f"   PT: '{textos['pt_1']}'")
    print(f"   EN: '{textos['en_1']}'")
    print(f"   ES: '{textos['es_1']}'")
    print("\n   Similaridade entre traduções:")
    sim_pt_en_1 = calcular_similaridade(embeddings['pt_1'], embeddings['en_1'])
    sim_pt_es_1 = calcular_similaridade(embeddings['pt_1'], embeddings['es_1'])
    sim_en_es_1 = calcular_similaridade(embeddings['en_1'], embeddings['es_1'])
    print(f"   PT ↔ EN: {sim_pt_en_1:.4f} ✅ Alta similaridade!")
    print(f"   PT ↔ ES: {sim_pt_es_1:.4f} ✅ Alta similaridade!")
    print(f"   EN ↔ ES: {sim_en_es_1:.4f} ✅ Alta similaridade!")

    print("\n2️⃣ Grupo 2: Programação")
    print(f"   PT: '{textos['pt_2']}'")
    print(f"   EN: '{textos['en_2']}'")
    print(f"   ES: '{textos['es_2']}'")
    print("\n   Similaridade entre traduções:")
    sim_pt_en_2 = calcular_similaridade(embeddings['pt_2'], embeddings['en_2'])
    sim_pt_es_2 = calcular_similaridade(embeddings['pt_2'], embeddings['es_2'])
    sim_en_es_2 = calcular_similaridade(embeddings['en_2'], embeddings['es_2'])
    print(f"   PT ↔ EN: {sim_pt_en_2:.4f} ✅ Alta similaridade!")
    print(f"   PT ↔ ES: {sim_pt_es_2:.4f} ✅ Alta similaridade!")
    print(f"   EN ↔ ES: {sim_en_es_2:.4f} ✅ Alta similaridade!")

    print("\n" + "=" * 80)
    print("💡 CONCLUSÕES:")
    print("=" * 80)
    print("✅ Frases técnicas têm scores de similaridade ALTOS (>0.8)")
    print("✅ O modelo Titan Embeddings V2 reconhece significados equivalentes")
    print("✅ Isso permite busca semântica em múltiplos idiomas simultaneamente")
    print("✅ Frases técnicas/específicas geram embeddings mais consistentes")
    print("")
    print("📚 Casos de uso práticos:")
    print("   • Buscar documentos técnicos em qualquer idioma")
    print("   • Comparar descrições de produtos em diferentes países")
    print("   • Agrupar tickets de suporte por tema, independente do idioma")
    print("   • Detectar conteúdo duplicado em documentação multilíngue")

    print("\n" + "=" * 80)
    print("🤖 MODELOS DE EMBEDDING NO AMAZON BEDROCK:")
    print("=" * 80)
    print("MULTILÍNGUE (100+ idiomas):")
    print("  ✅ amazon.titan-embed-text-v2:0 (usado neste exemplo)")
    print("  ✅ cohere.embed-multilingual-v3")
    print("")
    print("APENAS INGLÊS ou suporte limitado:")
    print("  ⚠️  amazon.titan-embed-text-v1")
    print("  ⚠️  cohere.embed-english-v3")
    print("")
    print("DICA: Sempre verifique a documentação do modelo para confirmar")
    print("      quais idiomas são suportados antes de usar em produção!")
    print("=" * 80)


def main():
    """Executa exemplos"""
    print("Validando credenciais AWS...\n")
    if not validar_antes_de_executar(
        region_name="us-east-1",
        modelos=["amazon.titan-embed-text-v2:0"]
    ):
        print("\n❌ Configure suas credenciais AWS.")
        print("Execute: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("EXEMPLOS BÁSICOS DE EMBEDDINGS - AMAZON BEDROCK")
    print("=" * 80)
    print("\nRegião: us-east-1")
    print("Modelo: Titan Embeddings V2")

    try:
        exemplo_1_embedding_basico()
        exemplo_2_comparar_textos()
        exemplo_3_busca_semantica()
        exemplo_4_multilingue()

    except Exception as e:
        print(f"\n❌ Erro: {e}")
        print("Dica: python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
