"""
Ejemplo Práctico: Tokenización en LLMs de Amazon Bedrock

3 ejemplos prácticos demostrando:
1. Cómo diferentes LLMs tokenizan el mismo texto
2. Mejores prácticas para optimizar mensajes
3. Comparación de precios y cuándo usar cada modelo

Región: us-east-1
"""

import boto3
import json
import sys
from dotenv import load_dotenv
load_dotenv()

from utils.aws_validator import validar_antes_de_executar


def exemplo_1_tokenizacao_pratica():
    """
    EJEMPLO 1: Tokenización en la Práctica con Diferentes LLMs

    Demuestra cómo el mismo texto es tokenizado de manera diferente
    por Claude, Mistral y Llama - con conteo real de tokens.
    """
    print("\n" + "=" * 80)
    print("EJEMPLO 1: Tokenización Práctica con Diferentes LLMs")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Textos de prueba variados
    textos = [
        "¡Hola, mundo!",
        "La Inteligencia Artificial está transformando la tecnología.",
        "The quick brown fox jumps over the lazy dog. 🦊",
    ]

    # Modelos disponibles en Bedrock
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

    print("\n📊 CONTEO REAL DE TOKENS POR MODELO\n")

    for i, texto in enumerate(textos, 1):
        print(f"{i}. Texto: '{texto}'")
        print(f"   Caracteres: {len(texto)}")
        print("-" * 80)

        for modelo in modelos:
            try:
                # Construye request específico para cada proveedor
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

                    print(f"   {modelo['nome']}: {tokens_input} tokens (entrada) + {tokens_output} (salida)")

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
                    # Mistral devuelve outputs pero no conteo explícito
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
                    # Llama tampoco devuelve conteo directo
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

                    print(f"   {modelo['nome']}: {tokens_input} tokens (entrada) + {tokens_output} (salida)")

            except Exception as e:
                print(f"   {modelo['nome']}: ⚠️  Error - {str(e)[:60]}")

        print()

    print("=" * 80)
    print("💡 OBSERVACIONES IMPORTANTES:")
    print("=" * 80)
    print("• Claude y Amazon Titan proporcionan conteo EXACTO de tokens vía API")
    print("• Mistral y Llama requieren estimaciones (no devuelven conteo de entrada)")
    print("• Mismo texto = diferentes conteos en cada modelo")
    print("• Emojis y caracteres especiales pueden usar múltiples tokens")
    print("• El portugués generalmente usa MÁS tokens que el inglés")
    print("=" * 80)


def exemplo_2_melhores_praticas():
    """
    EJEMPLO 2: Mejores Prácticas de Envío de Mensajes

    Compara prompts mal escritos vs optimizados, mostrando
    ahorro real de tokens y costos.
    """
    print("\n" + "=" * 80)
    print("EJEMPLO 2: Mejores Prácticas - Optimización de Prompts")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Prueba con diferentes modelos para demostrar consistencia de las prácticas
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

    # Pares: versión mala vs buena
    comparacoes = [
        {
            "titulo": "1. Eliminar Redundancia y Verbosidad",
            "ruim": "¡Hola! ¿Cómo estás? Me gustaría mucho que pudieras por favor ayudarme a explicar de forma clara y detallada qué es la inteligencia artificial, si es posible de manera simple.",
            "bom": "Explica inteligencia artificial en términos simples."
        },
        {
            "titulo": "2. Ser Directo al Punto",
            "ruim": "Estoy trabajando en un proyecto Python y me preguntaba si tal vez podrías dar algunos consejos de cómo mejorar el rendimiento del código.",
            "bom": "¿Cómo mejorar el rendimiento en Python?"
        },
        {
            "titulo": "3. Usar Estructura Eficiente",
            "ruim": "Necesito que analices mi código y veas si tiene problemas de seguridad y también si tiene problemas de rendimiento y también si está siguiendo las mejores prácticas.",
            "bom": "Analiza el código verificando:\n- Seguridad\n- Rendimiento\n- Mejores prácticas"
        },
    ]

    print("\n📊 COMPARACIÓN: PROMPTS MALOS vs OPTIMIZADOS\n")

    for modelo in modelos_teste:
        print(f"🤖 Probando con: {modelo['nome']}")
        print("=" * 80)

        economia_total = 0

        for comp in comparacoes:
            print(f"\n{comp['titulo']}")
            print("-" * 80)

            try:
                if modelo['provider'] == 'Anthropic':
                    # Prueba versión mala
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

                    # Prueba versión buena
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
                    # Prueba versión mala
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

                    # Prueba versión buena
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

                print(f"❌ MALO ({tokens_ruim} tokens):")
                print(f"   \"{comp['ruim']}\"")
                print()
                print(f"✅ BUENO ({tokens_bom} tokens):")
                print(f"   \"{comp['bom']}\"")
                print()
                print(f"💰 Ahorro: {economia_pct:.1f}% ({tokens_ruim - tokens_bom} tokens)")

            except Exception as e:
                print(f"⚠️  Error: {str(e)[:60]}")

        print(f"\n💰 Ahorro promedio con {modelo['nome']}: {economia_total:.1f}%")
        print("=" * 80)
        print()

    print("\n" + "=" * 80)
    print("🎯 REGLAS DE ORO PARA OPTIMIZACIÓN:")
    print("=" * 80)
    print("""
✓ SER DIRECTO - Elimina saludos y formalidades innecesarias
✓ SER CONCISO - Ve directo al punto, sin rodeos
✓ USAR LISTAS - Los puntos son más eficientes que texto corrido
✓ ELIMINAR REDUNDANCIA - No repitas la misma información
✓ CONTEXTO MÍNIMO - Envía solo lo necesario para la tarea

💡 ¡Estas prácticas funcionan en TODOS los modelos!

En producción con millones de requests:
• 50% menos tokens = 50% menos costo
• Respuestas más rápidas (menos procesamiento)
• Mejor experiencia del usuario
    """)
    print("=" * 80)


def exemplo_3_comparacao_precos():
    """
    EJEMPLO 3: Comparación de Precios y Utilidad

    Prueba los mismos prompts en diferentes modelos Claude,
    mostrando diferencia de tokens, costo y calidad.
    """
    print("\n" + "=" * 80)
    print("EJEMPLO 3: Comparación de Precios y Casos de Uso")
    print("=" * 80)

    bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Precios reales (USD por 1M tokens - Ene 2025)
    modelos = [
        {
            "id": "anthropic.claude-3-haiku-20240307-v1:0",
            "nome": "Claude 3 Haiku",
            "provider": "Anthropic",
            "preco_input": 0.25,
            "preco_output": 1.25,
            "contexto": "200k tokens",
            "uso": "Tareas simples y rápidas"
        },
        {
            "id": "anthropic.claude-3-sonnet-20240229-v1:0",
            "nome": "Claude 3 Sonnet",
            "provider": "Anthropic",
            "preco_input": 3.00,
            "preco_output": 15.00,
            "contexto": "200k tokens",
            "uso": "Balanceado: calidad + velocidad"
        },
        {
            "id": "amazon.titan-text-express-v1",
            "nome": "Amazon Titan Express",
            "provider": "Amazon",
            "preco_input": 0.20,
            "preco_output": 0.60,
            "contexto": "8k tokens",
            "uso": "Tareas simples, muy económico"
        },
        {
            "id": "mistral.mistral-7b-instruct-v0:2",
            "nome": "Mistral 7B Instruct",
            "provider": "Mistral",
            "preco_input": 0.15,
            "preco_output": 0.20,
            "contexto": "32k tokens",
            "uso": "Open source, bajo costo"
        },
    ]

    # Prompts de diferentes complejidades
    tarefas = [
        {
            "tipo": "MEDIA",
            "prompt": "Explica los principales beneficios de usar Python para ciencia de datos, listando 3 puntos principales.",
            "tokens_esperados": 150
        },
    ]

    print("\n💰 ANÁLISIS DETALLADO: COSTO, RENDIMIENTO Y CALIDAD\n")

    for tarefa in tarefas:
        print("=" * 80)
        print(f"📝 TAREA {tarefa['tipo']}")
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

                # Calcula costos
                custo_input = (tokens_input / 1_000_000) * modelo['preco_input']
                custo_output = (tokens_output / 1_000_000) * modelo['preco_output']
                custo_total = custo_input + custo_output

                # Costo para 10k solicitudes
                custo_10k = custo_total * 10_000

                print(f"\n📊 MÉTRICAS:")
                print(f"   • Tokens entrada: {tokens_input}")
                print(f"   • Tokens salida: {tokens_output}")
                print(f"   • Total: {tokens_total} tokens")
                print(f"   • Costo/request: ${custo_total:.6f}")
                print(f"   • Costo/10k requests: ${custo_10k:.2f}")
                print(f"   • Costo/1M requests: ${custo_total * 1_000_000:.2f}")

                print(f"\n💬 RESPUESTA COMPLETA:")
                print("-" * 80)
                # Muestra la respuesta completa sin truncamiento
                print(resposta)
                print("-" * 80)
                print()

            except Exception as e:
                print(f"\n⚠️  Error: {str(e)[:100]}")
                print()

        print("\n" + "=" * 80 + "\n")

    print("\n" + "=" * 80)
    print("📊 TABLA COMPARATIVA DE MODELOS")
    print("=" * 80)

    # Tabla comparativa
    print(f"\n{'Modelo':<25} {'Proveedor':<12} {'Precio Ent/Sal':<18} {'Contexto':<12} {'Mejor Para':<30}")
    print("-" * 100)

    for modelo in modelos:
        preco_str = f"${modelo['preco_input']:.2f}/${modelo['preco_output']:.2f}"
        print(f"{modelo['nome']:<25} {modelo['provider']:<12} {preco_str:<18} {modelo['contexto']:<12} {modelo['uso']:<30}")

    print("\n" + "=" * 80)
    print("💡 RECOMENDACIONES PRÁCTICAS POR MODELO:")
    print("=" * 80)
    print("""
1. AMAZON TITAN EXPRESS (¡más barato!)
   ✓ Tareas muy simples
   ✓ Clasificación básica
   ✓ Generación de texto corto
   ✓ Costo ultra-bajo ($0.20/$0.60 por 1M)

2. MISTRAL 7B (open source)
   ✓ Contexto grande (32k tokens)
   ✓ Bajo costo ($0.15/$0.20 por 1M)
   ✓ Buen rendimiento general
   ✓ Ideal para experimentación

3. CLAUDE HAIKU (rápido y eficiente)
   ✓ Respuestas rápidas y precisas
   ✓ Clasificación avanzada
   ✓ Extracción de datos estructurados
   ✓ Alto volumen de solicitudes

4. CLAUDE SONNET (mejor calidad)
   ✓ Análisis complejo
   ✓ Generación de código
   ✓ Razonamiento multi-etapas
   ✓ Tareas que requieren matiz

🎯 ESTRATEGIA HÍBRIDA (ahorra hasta 80%):
   • Usa Titan/Mistral para triaje inicial
   • Usa Haiku para tareas intermedias
   • Usa Sonnet solo para casos complejos
   • Ejemplo: Titan filtra 60%, Haiku 30%, Sonnet 10%

💰 COMPARACIÓN DE COSTOS (1M requests simples):
   • Titan: ~$25
   • Mistral: ~$17.50
   • Haiku: ~$62.50
   • Sonnet: ~$750

   ¡AHORRO usando estrategia híbrida: hasta 80%!
    """)
    print("=" * 80)


def main():
    """Ejecuta los 3 ejemplos prácticos"""

    print("Validando credenciales AWS...\n")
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
        print("\n❌ Configura tus credenciales AWS antes de continuar.")
        print("Ejecuta: python test_credentials.py")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("TOKENIZACIÓN EN LLMS - 3 EJEMPLOS PRÁCTICOS")
    print("=" * 80)
    print("\nRegión: us-east-1")
    print("Modelos: Claude 3, Amazon Titan, Mistral, Llama 3")

    try:
        # Ejemplo 1: Tokenización práctica
        exemplo_1_tokenizacao_pratica()
        input("\n▶ Presiona ENTER para continuar al Ejemplo 2...")

        # Ejemplo 2: Mejores prácticas
        exemplo_2_melhores_praticas()
        input("\n▶ Presiona ENTER para continuar al Ejemplo 3...")

        # Ejemplo 3: Comparación de precios
        exemplo_3_comparacao_precos()

    except KeyboardInterrupt:
        print("\n\n❌ Interrumpido por el usuario.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTip: Verifica si los modelos están habilitados en Bedrock")
        print("      python test_credentials.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
