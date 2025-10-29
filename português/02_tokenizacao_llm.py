"""
Exemplo Prático: Tokenização em LLMs do Amazon Bedrock

3 exemplos práticos demonstrando:
1. Como diferentes LLMs tokenizam o mesmo texto
2. Melhores práticas para otimizar mensagens
3. Comparação de preços e quando usar cada modelo

Região: us-east-1
"""

import boto3
import json
import sys
from dotenv import load_dotenv
load_dotenv()

from utils.aws_validator import validar_antes_de_executar


def exemplo_1_tokenizacao_pratica():
    """
    EXEMPLO 1: Tokenização na Prática com Diferentes LLMs

    Demonstra como o mesmo texto é tokenizado diferentemente
    por Claude, Mistral e Llama - com contagem real de tokens.
    """
    print("\n" + "=" * 80)
    print("EXEMPLO 1: Tokenização Prática com Diferentes LLMs")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Textos de teste variados
    textos = [
        "Olá, mundo!",
        "Inteligência Artificial está transformando a tecnologia.",
        "The quick brown fox jumps over the lazy dog. 🦊",
    ]

    # Modelos disponíveis no Bedrock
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

    print("\n📊 CONTAGEM REAL DE TOKENS POR MODELO\n")

    for i, texto in enumerate(textos, 1):
        print(f"{i}. Texto: '{texto}'")
        print(f"   Caracteres: {len(texto)}")
        print("-" * 80)

        for modelo in modelos:
            try:
                # Monta request específico para cada provider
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

                    print(f"   {modelo['nome']}: {tokens_input} tokens (entrada) + {tokens_output} (saída)")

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
                    # Mistral retorna outputs mas não contagem explícita
                    tokens_estimado = len(texto.split()) + 3

                    print(f"   {modelo['nome']}: ~{tokens_estimado} tokens (estimado)")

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
                    # Llama também não retorna contagem direta
                    tokens_estimado = len(texto.split()) + 3

                    print(f"   {modelo['nome']}: ~{tokens_estimado} tokens (estimado)")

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

                    print(f"   {modelo['nome']}: {tokens_input} tokens (entrada) + {tokens_output} (saída)")

            except Exception as e:
                print(f"   {modelo['nome']}: ⚠️  Erro - {str(e)[:60]}")

        print()

    print("=" * 80)
    print("💡 OBSERVAÇÕES IMPORTANTES:")
    print("=" * 80)
    print("• Claude e Amazon Titan fornecem contagem EXATA de tokens via API")
    print("• Mistral e Llama requerem estimativas (não retornam contagem de input)")
    print("• Mesmo texto = diferentes contagens em cada modelo")
    print("• Emojis e caracteres especiais podem usar múltiplos tokens")
    print("• Português geralmente usa MAIS tokens que inglês")
    print("=" * 80)


def exemplo_2_melhores_praticas():
    """
    EXEMPLO 2: Melhores Práticas de Envio de Mensagens

    Compara prompts mal escritos vs otimizados, mostrando
    economia real de tokens e custos.
    """
    print("\n" + "=" * 80)
    print("EXEMPLO 2: Melhores Práticas - Otimização de Prompts")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Testa com diferentes modelos para demonstrar consistência das práticas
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

    # Pares: versão ruim vs boa
    comparacoes = [
        {
            "titulo": "1. Eliminar Redundância e Prolixidade",
            "ruim": "Olá! Como você está? Eu gostaria muito que você pudesse por favor me ajudar a explicar de forma clara e detalhada o que é inteligência artificial, se possível de maneira simples.",
            "bom": "Explique inteligência artificial em termos simples."
        },
        {
            "titulo": "2. Ser Direto ao Ponto",
            "ruim": "Estou trabalhando num projeto Python e estava me perguntando se você talvez pudesse dar algumas dicas de como melhorar a performance do código.",
            "bom": "Como melhorar performance em Python?"
        },
        {
            "titulo": "3. Usar Estrutura Eficiente",
            "ruim": "Preciso que você analise meu código e veja se tem problemas de segurança e também se tem problemas de performance e também se está seguindo as melhores práticas.",
            "bom": "Analise o código verificando:\n- Segurança\n- Performance\n- Melhores práticas"
        },
    ]

    print("\n📊 COMPARAÇÃO: PROMPTS RUINS vs OTIMIZADOS\n")

    for modelo in modelos_teste:
        print(f"🤖 Testando com: {modelo['nome']}")
        print("=" * 80)

        economia_total = 0

        for comp in comparacoes:
            print(f"\n{comp['titulo']}")
            print("-" * 80)

            try:
                if modelo['provider'] == 'Anthropic':
                    # Testa versão ruim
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

                    # Testa versão boa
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
                    # Testa versão ruim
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

                    # Testa versão boa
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

                print(f"❌ RUIM ({tokens_ruim} tokens):")
                print(f"   \"{comp['ruim']}\"")
                print()
                print(f"✅ BOM ({tokens_bom} tokens):")
                print(f"   \"{comp['bom']}\"")
                print()
                print(f"💰 Economia: {economia_pct:.1f}% ({tokens_ruim - tokens_bom} tokens)")

            except Exception as e:
                print(f"⚠️  Erro: {str(e)[:60]}")

        print(f"\n💰 Economia média com {modelo['nome']}: {economia_total:.1f}%")
        print("=" * 80)
        print()

    print("\n" + "=" * 80)
    print("🎯 REGRAS DE OURO PARA OTIMIZAÇÃO:")
    print("=" * 80)
    print("""
✓ SER DIRETO - Elimine saudações e formalidades desnecessárias
✓ SER CONCISO - Vá direto ao ponto, sem rodeios
✓ USAR LISTAS - Bullet points são mais eficientes que texto corrido
✓ REMOVER REDUNDÂNCIA - Não repita a mesma informação
✓ CONTEXTO MÍNIMO - Envie apenas o necessário para a tarefa

💡 Essas práticas funcionam em TODOS os modelos!

Em produção com milhões de requests:
• 50% menos tokens = 50% menos custo
• Respostas mais rápidas (menos processamento)
• Melhor experiência do usuário
    """)
    print("=" * 80)


def exemplo_3_comparacao_precos():
    """
    EXEMPLO 3: Comparação de Preços e Utilidade

    Testa os mesmos prompts em diferentes modelos Claude,
    mostrando diferença de tokens, custo e qualidade.
    """
    print("\n" + "=" * 80)
    print("EXEMPLO 3: Comparação de Preços e Casos de Uso")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Preços reais (USD por 1M tokens - Jan 2025)
    modelos = [
        {
            "id": "anthropic.claude-3-haiku-20240307-v1:0",
            "nome": "Claude 3 Haiku",
            "provider": "Anthropic",
            "preco_input": 0.25,
            "preco_output": 1.25,
            "contexto": "200k tokens",
            "uso": "Tarefas simples e rápidas"
        },
        {
            "id": "anthropic.claude-3-sonnet-20240229-v1:0",
            "nome": "Claude 3 Sonnet",
            "provider": "Anthropic",
            "preco_input": 3.00,
            "preco_output": 15.00,
            "contexto": "200k tokens",
            "uso": "Balanceado: qualidade + velocidade"
        },
        {
            "id": "amazon.titan-text-express-v1",
            "nome": "Amazon Titan Express",
            "provider": "Amazon",
            "preco_input": 0.20,
            "preco_output": 0.60,
            "contexto": "8k tokens",
            "uso": "Tarefas simples, muito econômico"
        },
        {
            "id": "mistral.mistral-7b-instruct-v0:2",
            "nome": "Mistral 7B Instruct",
            "provider": "Mistral",
            "preco_input": 0.15,
            "preco_output": 0.20,
            "contexto": "32k tokens",
            "uso": "Open source, baixo custo"
        },
    ]

    # Prompts de diferentes complexidades
    tarefas = [
        {
            "tipo": "MÉDIA",
            "prompt": "Explique os principais benefícios de usar Python para ciência de dados, listando 3 pontos principais.",
            "tokens_esperados": 150
        },
    ]

    print("\n💰 ANÁLISE DETALHADA: CUSTO, PERFORMANCE E QUALIDADE\n")

    for tarefa in tarefas:
        print("=" * 80)
        print(f"📝 TAREFA {tarefa['tipo']}")
        print("=" * 80)
        print(f"\n🔹 PROMPT COMPLETO:\n")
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

                # Calcula custos
                custo_input = (tokens_input / 1_000_000) * modelo['preco_input']
                custo_output = (tokens_output / 1_000_000) * modelo['preco_output']
                custo_total = custo_input + custo_output

                # Custo para 10k requisições
                custo_10k = custo_total * 10_000

                print(f"\n📊 MÉTRICAS:")
                print(f"   • Tokens entrada: {tokens_input}")
                print(f"   • Tokens saída: {tokens_output}")
                print(f"   • Total: {tokens_total} tokens")
                print(f"   • Custo/request: ${custo_total:.6f}")
                print(f"   • Custo/10k requests: ${custo_10k:.2f}")
                print(f"   • Custo/1M requests: ${custo_total * 1_000_000:.2f}")

                print(f"\n💬 RESPOSTA COMPLETA:")
                print("-" * 80)
                # Exibe a resposta completa sem truncamento
                print(resposta)
                print("-" * 80)
                print()

            except Exception as e:
                print(f"\n⚠️  Erro: {str(e)[:100]}")
                print()

        print("\n" + "=" * 80 + "\n")

    print("\n" + "=" * 80)
    print("📊 TABELA COMPARATIVA DE MODELOS")
    print("=" * 80)

    # Tabela comparativa
    print(f"\n{'Modelo':<25} {'Provider':<12} {'Preço In/Out':<18} {'Contexto':<12} {'Melhor Para':<30}")
    print("-" * 100)

    for modelo in modelos:
        preco_str = f"${modelo['preco_input']:.2f}/${modelo['preco_output']:.2f}"
        print(f"{modelo['nome']:<25} {modelo['provider']:<12} {preco_str:<18} {modelo['contexto']:<12} {modelo['uso']:<30}")

    print("\n" + "=" * 80)
    print("💡 RECOMENDAÇÕES PRÁTICAS POR MODELO:")
    print("=" * 80)
    print("""
1. AMAZON TITAN EXPRESS (mais barato!)
   ✓ Tarefas muito simples
   ✓ Classificação básica
   ✓ Geração de texto curto
   ✓ Custo ultra-baixo ($0.20/$0.60 por 1M)

2. MISTRAL 7B (open source)
   ✓ Contexto grande (32k tokens)
   ✓ Baixo custo ($0.15/$0.20 por 1M)
   ✓ Boa performance geral
   ✓ Ideal para experimentação

3. CLAUDE HAIKU (rápido e eficiente)
   ✓ Respostas rápidas e precisas
   ✓ Classificação avançada
   ✓ Extração de dados estruturados
   ✓ Alto volume de requisições

4. CLAUDE SONNET (melhor qualidade)
   ✓ Análise complexa
   ✓ Geração de código
   ✓ Raciocínio multi-etapas
   ✓ Tarefas que exigem nuance

🎯 ESTRATÉGIA HÍBRIDA (economize até 80%):
   • Use Titan/Mistral para triagem inicial
   • Use Haiku para tarefas intermediárias
   • Use Sonnet apenas para casos complexos
   • Exemplo: Titan filtra 60%, Haiku 30%, Sonnet 10%

💰 COMPARAÇÃO DE CUSTOS (1M requests simples):
   • Titan: ~$25
   • Mistral: ~$17.50
   • Haiku: ~$62.50
   • Sonnet: ~$750

   ECONOMIA usando estratégia híbrida: até 80%!
    """)
    print("=" * 80)


def main():
    """Executa os 3 exemplos práticos"""

    print("Validando credenciais AWS...\n")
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
        print("\n❌ Configure suas credenciais AWS antes de continuar.")
        print("Execute: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("TOKENIZAÇÃO EM LLMS - 3 EXEMPLOS PRÁTICOS")
    print("=" * 80)
    print("\nRegião: us-east-1")
    print("Modelos: Claude 3, Amazon Titan, Mistral, Llama 3")

    try:
        # Exemplo 1: Tokenização prática
        exemplo_1_tokenizacao_pratica()
        input("\n▶ Pressione ENTER para continuar para o Exemplo 2...")

        # Exemplo 2: Melhores práticas
        exemplo_2_melhores_praticas()
        input("\n▶ Pressione ENTER para continuar para o Exemplo 3...")

        # Exemplo 3: Comparação de preços
        exemplo_3_comparacao_precos()

    except KeyboardInterrupt:
        print("\n\n❌ Interrompido pelo usuário.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Erro: {e}")
        print("\nDica: Verifique se os modelos estão habilitados no Bedrock")
        print("      python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
