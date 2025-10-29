"""
Practical Example: Tokenization in Amazon Bedrock LLMs

3 practical examples demonstrating:
1. How different LLMs tokenize the same text
2. Best practices for optimizing messages
3. Price comparison and when to use each model

Region: us-east-1
"""

import boto3
import json
import sys
from dotenv import load_dotenv
load_dotenv()

from utils.aws_validator import validar_antes_de_executar


def exemplo_1_tokenizacao_pratica():
    """
    EXAMPLE 1: Practical Tokenization with Different LLMs

    Demonstrates how the same text is tokenized differently
    by Claude, Mistral, and Llama - with real token counts.
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Practical Tokenization with Different LLMs")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Varied test texts
    textos = [
        "Hello, world!",
        "Artificial Intelligence is transforming technology.",
        "The quick brown fox jumps over the lazy dog. 🦊",
    ]

    # Available models in Bedrock
    modelos = [
        {
            "id": "anthropic.claude-3-haiku-20240307-v1:0",
            "nome": "Claude 3 Haiku",
            "provider": "Anthropic"
        },
        {
            "id": "mistral.mistral-7b-instruct-v0:2",
            "nome": "Mistral 7B",
            "provider": "Mistral"
        },
        {
            "id": "meta.llama3-8b-instruct-v1:0",
            "nome": "Llama 3 8B",
            "provider": "Meta"
        },
        {
            "id": "amazon.titan-text-express-v1",
            "nome": "Amazon Titan Text Express",
            "provider": "Amazon"
        },
    ]

    print("\n📊 REAL TOKEN COUNT BY MODEL\n")

    for i, texto in enumerate(textos, 1):
        print(f"{i}. Text: '{texto}'")
        print(f"   Characters: {len(texto)}")
        print("-" * 80)

        for modelo in modelos:
            try:
                # Build specific request for each provider
                if modelo['provider'] == 'Anthropic':
                    body = json.dumps({
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": 10,
                        "messages": [{"role": "user", "content": texto}]
                    })

                    response = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body
                    )

                    result = json.loads(response['body'].read())
                    tokens_input = result['usage']['input_tokens']
                    tokens_output = result['usage']['output_tokens']

                    print(f"   {modelo['nome']}: {tokens_input} tokens (input) + {tokens_output} (output)")

                elif modelo['provider'] == 'Mistral':
                    body = json.dumps({
                        "prompt": f"<s>[INST] {texto} [/INST]",
                        "max_tokens": 10,
                        "temperature": 0.5
                    })

                    response = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body
                    )

                    result = json.loads(response['body'].read())
                    # Mistral returns outputs but no explicit count
                    tokens_estimado = len(texto.split()) + 3

                    print(f"   {modelo['nome']}: ~{tokens_estimado} tokens (estimated)")

                elif modelo['provider'] == 'Meta':
                    body = json.dumps({
                        "prompt": texto,
                        "max_gen_len": 10,
                        "temperature": 0.5
                    })

                    response = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body
                    )

                    result = json.loads(response['body'].read())
                    # Llama also doesn't return direct count
                    tokens_estimado = len(texto.split()) + 3

                    print(f"   {modelo['nome']}: ~{tokens_estimado} tokens (estimated)")

                elif modelo['provider'] == 'Amazon':
                    body = json.dumps({
                        "inputText": texto,
                        "textGenerationConfig": {
                            "maxTokenCount": 10,
                            "temperature": 0.5
                        }
                    })

                    response = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body
                    )

                    result = json.loads(response['body'].read())
                    tokens_input = result.get('inputTextTokenCount', len(texto.split()) + 3)
                    tokens_output = result['results'][0]['tokenCount']

                    print(f"   {modelo['nome']}: {tokens_input} tokens (input) + {tokens_output} (output)")

            except Exception as e:
                print(f"   {modelo['nome']}: ⚠️  Error - {str(e)[:60]}")

        print()

    print("=" * 80)
    print("💡 IMPORTANT OBSERVATIONS:")
    print("=" * 80)
    print("• Claude and Amazon Titan provide EXACT token count via API")
    print("• Mistral and Llama require estimates (don't return input count)")
    print("• Same text = different counts in each model")
    print("• Emojis and special characters may use multiple tokens")
    print("• Portuguese generally uses MORE tokens than English")
    print("=" * 80)


def exemplo_2_melhores_praticas():
    """
    EXAMPLE 2: Best Practices for Sending Messages

    Compares poorly written vs optimized prompts, showing
    real token and cost savings.
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Best Practices - Prompt Optimization")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Test with different models to demonstrate consistency of practices
    modelos_teste = [
        {
            "id": "anthropic.claude-3-haiku-20240307-v1:0",
            "nome": "Claude 3 Haiku",
            "provider": "Anthropic"
        },
        {
            "id": "amazon.titan-text-express-v1",
            "nome": "Amazon Titan",
            "provider": "Amazon"
        }
    ]

    # Pairs: bad version vs good
    comparacoes = [
        {
            "titulo": "1. Eliminate Redundancy and Wordiness",
            "ruim": "Hello! How are you? I would really like it if you could please help me explain in a clear and detailed way what artificial intelligence is, if possible in a simple manner.",
            "bom": "Explain artificial intelligence in simple terms."
        },
        {
            "titulo": "2. Be Direct",
            "ruim": "I'm working on a Python project and was wondering if you could perhaps give some tips on how to improve code performance.",
            "bom": "How to improve Python performance?"
        },
        {
            "titulo": "3. Use Efficient Structure",
            "ruim": "I need you to analyze my code and see if there are security issues and also if there are performance issues and also if it's following best practices.",
            "bom": "Analyze the code checking:\n- Security\n- Performance\n- Best practices"
        },
    ]

    print("\n📊 COMPARISON: BAD vs OPTIMIZED PROMPTS\n")

    for modelo in modelos_teste:
        print(f"🤖 Testing with: {modelo['nome']}")
        print("=" * 80)

        economia_total = 0

        for comp in comparacoes:
            print(f"\n{comp['titulo']}")
            print("-" * 80)

            try:
                if modelo['provider'] == 'Anthropic':
                    # Test bad version
                    body_ruim = json.dumps({
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": comp['ruim']}]
                    })

                    response_ruim = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body_ruim
                    )

                    result_ruim = json.loads(response_ruim['body'].read())
                    tokens_ruim = result_ruim['usage']['input_tokens']

                    # Test good version
                    body_bom = json.dumps({
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": comp['bom']}]
                    })

                    response_bom = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body_bom
                    )

                    result_bom = json.loads(response_bom['body'].read())
                    tokens_bom = result_bom['usage']['input_tokens']

                elif modelo['provider'] == 'Amazon':
                    # Test bad version
                    body_ruim = json.dumps({
                        "inputText": comp['ruim'],
                        "textGenerationConfig": {
                            "maxTokenCount": 50,
                            "temperature": 0.5
                        }
                    })

                    response_ruim = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body_ruim
                    )

                    result_ruim = json.loads(response_ruim['body'].read())
                    tokens_ruim = result_ruim.get('inputTextTokenCount', len(comp['ruim'].split()) + 3)

                    # Test good version
                    body_bom = json.dumps({
                        "inputText": comp['bom'],
                        "textGenerationConfig": {
                            "maxTokenCount": 50,
                            "temperature": 0.5
                        }
                    })

                    response_bom = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body_bom
                    )

                    result_bom = json.loads(response_bom['body'].read())
                    tokens_bom = result_bom.get('inputTextTokenCount', len(comp['bom'].split()) + 3)

                economia_pct = ((tokens_ruim - tokens_bom) / tokens_ruim) * 100
                economia_total += economia_pct / len(comparacoes)

                print(f"❌ BAD ({tokens_ruim} tokens):")
                print(f"   \"{comp['ruim']}\"")
                print()
                print(f"✅ GOOD ({tokens_bom} tokens):")
                print(f"   \"{comp['bom']}\"")
                print()
                print(f"💰 Savings: {economia_pct:.1f}% ({tokens_ruim - tokens_bom} tokens)")

            except Exception as e:
                print(f"⚠️  Error: {str(e)[:60]}")

        print(f"\n💰 Average savings with {modelo['nome']}: {economia_total:.1f}%")
        print("=" * 80)
        print()

    print("\n" + "=" * 80)
    print("🎯 GOLDEN RULES FOR OPTIMIZATION:")
    print("=" * 80)
    print("""
✓ BE DIRECT - Eliminate unnecessary greetings and formalities
✓ BE CONCISE - Get straight to the point, no beating around the bush
✓ USE LISTS - Bullet points are more efficient than prose
✓ REMOVE REDUNDANCY - Don't repeat the same information
✓ MINIMAL CONTEXT - Send only what's necessary for the task

💡 These practices work across ALL models!

In production with millions of requests:
• 50% fewer tokens = 50% less cost
• Faster responses (less processing)
• Better user experience
    """)
    print("=" * 80)


def exemplo_3_comparacao_precos():
    """
    EXAMPLE 3: Price and Utility Comparison

    Tests the same prompts across different Claude models,
    showing token differences, cost, and quality.
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Price Comparison and Use Cases")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Real prices (USD per 1M tokens - Jan 2025)
    modelos = [
        {
            "id": "anthropic.claude-3-haiku-20240307-v1:0",
            "nome": "Claude 3 Haiku",
            "provider": "Anthropic",
            "preco_input": 0.25,
            "preco_output": 1.25,
            "contexto": "200k tokens",
            "uso": "Simple and fast tasks"
        },
        {
            "id": "anthropic.claude-3-sonnet-20240229-v1:0",
            "nome": "Claude 3 Sonnet",
            "provider": "Anthropic",
            "preco_input": 3.00,
            "preco_output": 15.00,
            "contexto": "200k tokens",
            "uso": "Balanced: quality + speed"
        },
        {
            "id": "amazon.titan-text-express-v1",
            "nome": "Amazon Titan Express",
            "provider": "Amazon",
            "preco_input": 0.20,
            "preco_output": 0.60,
            "contexto": "8k tokens",
            "uso": "Simple tasks, very economical"
        },
        {
            "id": "mistral.mistral-7b-instruct-v0:2",
            "nome": "Mistral 7B Instruct",
            "provider": "Mistral",
            "preco_input": 0.15,
            "preco_output": 0.20,
            "contexto": "32k tokens",
            "uso": "Open source, low cost"
        },
    ]

    # Prompts of different complexities
    tarefas = [
        {
            "tipo": "MEDIUM",
            "prompt": "Explain the main benefits of using Python for data science, listing 3 key points.",
            "tokens_esperados": 150
        },
    ]

    print("\n💰 DETAILED ANALYSIS: COST, PERFORMANCE, AND QUALITY\n")

    for tarefa in tarefas:
        print("=" * 80)
        print(f"📝 {tarefa['tipo']} TASK")
        print("=" * 80)
        print(f"\n🔹 FULL PROMPT:\n")
        print(tarefa['prompt'])
        print("\n" + "-" * 80)

        for modelo in modelos:
            try:
                print(f"\n🤖 {modelo['nome']} ({modelo['provider']})")
                print("-" * 80)

                if modelo['provider'] == 'Anthropic':
                    body = json.dumps({
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": tarefa['tokens_esperados'],
                        "messages": [{"role": "user", "content": tarefa['prompt']}]
                    })

                    response = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body
                    )

                    result = json.loads(response['body'].read())
                    tokens_input = result['usage']['input_tokens']
                    tokens_output = result['usage']['output_tokens']
                    resposta = result['content'][0]['text']

                elif modelo['provider'] == 'Amazon':
                    body = json.dumps({
                        "inputText": tarefa['prompt'],
                        "textGenerationConfig": {
                            "maxTokenCount": tarefa['tokens_esperados'],
                            "temperature": 0.7
                        }
                    })

                    response = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body
                    )

                    result = json.loads(response['body'].read())
                    tokens_input = result.get('inputTextTokenCount', len(tarefa['prompt'].split()) + 5)
                    tokens_output = result['results'][0]['tokenCount']
                    resposta = result['results'][0]['outputText']

                elif modelo['provider'] == 'Mistral':
                    body = json.dumps({
                        "prompt": f"<s>[INST] {tarefa['prompt']} [/INST]",
                        "max_tokens": tarefa['tokens_esperados'],
                        "temperature": 0.7
                    })

                    response = bedrock.invoke_model(
                        modelId=modelo['id'],
                        body=body
                    )

                    result = json.loads(response['body'].read())
                    tokens_input = len(tarefa['prompt'].split()) + 5
                    tokens_output = len(result['outputs'][0]['text'].split())
                    resposta = result['outputs'][0]['text']

                tokens_total = tokens_input + tokens_output

                # Calculate costs
                custo_input = (tokens_input / 1_000_000) * modelo['preco_input']
                custo_output = (tokens_output / 1_000_000) * modelo['preco_output']
                custo_total = custo_input + custo_output

                # Cost for 10k requests
                custo_10k = custo_total * 10_000

                print(f"\n📊 METRICS:")
                print(f"   • Input tokens: {tokens_input}")
                print(f"   • Output tokens: {tokens_output}")
                print(f"   • Total: {tokens_total} tokens")
                print(f"   • Cost/request: ${custo_total:.6f}")
                print(f"   • Cost/10k requests: ${custo_10k:.2f}")
                print(f"   • Cost/1M requests: ${custo_total * 1_000_000:.2f}")

                print(f"\n💬 FULL RESPONSE:")
                print("-" * 80)
                # Display full response without truncation
                print(resposta)
                print("-" * 80)
                print()

            except Exception as e:
                print(f"\n⚠️  Error: {str(e)[:100]}")
                print()

        print("\n" + "=" * 80 + "\n")

    print("\n" + "=" * 80)
    print("📊 COMPARATIVE MODEL TABLE")
    print("=" * 80)

    # Comparative table
    print(f"\n{'Model':<25} {'Provider':<12} {'Price In/Out':<18} {'Context':<12} {'Best For':<30}")
    print("-" * 100)

    for modelo in modelos:
        preco_str = f"${modelo['preco_input']:.2f}/${modelo['preco_output']:.2f}"
        print(f"{modelo['nome']:<25} {modelo['provider']:<12} {preco_str:<18} {modelo['contexto']:<12} {modelo['uso']:<30}")

    print("\n" + "=" * 80)
    print("💡 PRACTICAL RECOMMENDATIONS BY MODEL:")
    print("=" * 80)
    print("""
1. AMAZON TITAN EXPRESS (cheapest!)
   ✓ Very simple tasks
   ✓ Basic classification
   ✓ Short text generation
   ✓ Ultra-low cost ($0.20/$0.60 per 1M)

2. MISTRAL 7B (open source)
   ✓ Large context (32k tokens)
   ✓ Low cost ($0.15/$0.20 per 1M)
   ✓ Good general performance
   ✓ Ideal for experimentation

3. CLAUDE HAIKU (fast and efficient)
   ✓ Fast and accurate responses
   ✓ Advanced classification
   ✓ Structured data extraction
   ✓ High volume of requests

4. CLAUDE SONNET (best quality)
   ✓ Complex analysis
   ✓ Code generation
   ✓ Multi-step reasoning
   ✓ Tasks requiring nuance

🎯 HYBRID STRATEGY (save up to 80%):
   • Use Titan/Mistral for initial triage
   • Use Haiku for intermediate tasks
   • Use Sonnet only for complex cases
   • Example: Titan filters 60%, Haiku 30%, Sonnet 10%

💰 COST COMPARISON (1M simple requests):
   • Titan: ~$25
   • Mistral: ~$17.50
   • Haiku: ~$62.50
   • Sonnet: ~$750

   SAVINGS using hybrid strategy: up to 80%!
    """)
    print("=" * 80)


def main():
    """Runs the 3 practical examples"""

    print("Validating AWS credentials...\n")
    if not validar_antes_de_executar(
        region_name="us-east-1",
        modelos=[
            "anthropic.claude-3-haiku-20240307-v1:0",
            "anthropic.claude-3-sonnet-20240229-v1:0",
            "mistral.mistral-7b-instruct-v0:2",
            "meta.llama3-8b-instruct-v1:0",
            "amazon.titan-text-express-v1"
        ]
    ):
        print("\n❌ Configure your AWS credentials before continuing.")
        print("Run: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("TOKENIZATION IN LLMS - 3 PRACTICAL EXAMPLES")
    print("=" * 80)
    print("\nRegion: us-east-1")
    print("Models: Claude 3, Amazon Titan, Mistral, Llama 3")

    try:
        # Example 1: Practical tokenization
        exemplo_1_tokenizacao_pratica()
        input("\n▶ Press ENTER to continue to Example 2...")

        # Example 2: Best practices
        exemplo_2_melhores_praticas()
        input("\n▶ Press ENTER to continue to Example 3...")

        # Example 3: Price comparison
        exemplo_3_comparacao_precos()

    except KeyboardInterrupt:
        print("\n\n❌ Interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTip: Check if the models are enabled in Bedrock")
        print("      python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
