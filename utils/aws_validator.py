"""
Validador de credenciais e configuração AWS para Bedrock

Este módulo fornece funções para validar credenciais AWS e verificar
acesso aos modelos do Bedrock antes de executar os exemplos.
"""

import boto3
from botocore.exceptions import (
    ClientError,
    NoCredentialsError,
    PartialCredentialsError,
    ProfileNotFound
)
import sys
from typing import Tuple, List, Optional


class AWSValidator:
    """Valida credenciais e acesso ao AWS Bedrock"""

    def __init__(self, region_name: str = "us-east-1"):
        """
        Inicializa o validador

        Args:
            region_name: Região AWS a validar
        """
        self.region_name = region_name

    def validar_credenciais(self) -> Tuple[bool, str]:
        """
        Valida se as credenciais AWS estão configuradas

        Returns:
            Tupla (sucesso: bool, mensagem: str)
        """
        try:
            # Tenta criar cliente STS para verificar credenciais
            sts = boto3.client('sts', region_name=self.region_name)
            identity = sts.get_caller_identity()

            account_id = identity['Account']
            arn = identity['Arn']

            return True, f"✓ Credenciais válidas!\n  Conta: {account_id}\n  ARN: {arn}"

        except NoCredentialsError:
            return False, (
                "✗ ERRO: Credenciais AWS não encontradas!\n\n"
                "Configure suas credenciais de uma das formas:\n"
                "1. Variáveis de ambiente:\n"
                "   export AWS_ACCESS_KEY_ID='sua_access_key'\n"
                "   export AWS_SECRET_ACCESS_KEY='sua_secret_key'\n"
                "   export AWS_REGION='us-east-1'\n\n"
                "2. Arquivo .env no diretório do projeto:\n"
                "   cp .env.example .env\n"
                "   # Edite .env com suas credenciais\n\n"
                "3. AWS CLI:\n"
                "   aws configure"
            )

        except PartialCredentialsError:
            return False, (
                "✗ ERRO: Credenciais AWS incompletas!\n\n"
                "Certifique-se de configurar:\n"
                "- AWS_ACCESS_KEY_ID\n"
                "- AWS_SECRET_ACCESS_KEY\n"
                "- AWS_REGION (opcional, padrão: us-east-1)"
            )

        except ProfileNotFound as e:
            return False, f"✗ ERRO: Perfil AWS não encontrado: {e}"

        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'InvalidClientTokenId':
                return False, "✗ ERRO: Access Key ID inválido!"
            elif error_code == 'SignatureDoesNotMatch':
                return False, "✗ ERRO: Secret Access Key incorreto!"
            else:
                return False, f"✗ ERRO ao validar credenciais: {e}"

        except Exception as e:
            return False, f"✗ ERRO inesperado ao validar credenciais: {e}"

    def validar_acesso_bedrock(self) -> Tuple[bool, str]:
        """
        Valida se tem acesso ao serviço Bedrock

        Returns:
            Tupla (sucesso: bool, mensagem: str)
        """
        try:
            bedrock = boto3.client('bedrock', region_name=self.region_name)

            # Tenta listar modelos para verificar acesso
            response = bedrock.list_foundation_models()

            num_models = len(response.get('modelSummaries', []))

            return True, f"✓ Acesso ao Bedrock confirmado!\n  Região: {self.region_name}\n  Modelos disponíveis: {num_models}"

        except ClientError as e:
            error_code = e.response['Error']['Code']

            if error_code == 'AccessDeniedException':
                return False, (
                    "✗ ERRO: Acesso negado ao Bedrock!\n\n"
                    "Sua conta AWS precisa ter permissões para o Bedrock.\n"
                    "Adicione a política 'AmazonBedrockFullAccess' ao seu usuário/role.\n\n"
                    "Ou crie uma política customizada:\n"
                    "{\n"
                    '  "Version": "2012-10-17",\n'
                    '  "Statement": [\n'
                    "    {\n"
                    '      "Effect": "Allow",\n'
                    '      "Action": [\n'
                    '        "bedrock:InvokeModel",\n'
                    '        "bedrock:ListFoundationModels"\n'
                    "      ],\n"
                    '      "Resource": "*"\n'
                    "    }\n"
                    "  ]\n"
                    "}"
                )
            elif error_code == 'UnrecognizedClientException':
                return False, (
                    f"✗ ERRO: Região '{self.region_name}' não suporta Bedrock!\n\n"
                    "Regiões suportadas:\n"
                    "- us-east-1 (N. Virginia)\n"
                    "- us-west-2 (Oregon)\n"
                    "- ap-northeast-1 (Tokyo)\n"
                    "- eu-central-1 (Frankfurt)\n"
                    "- ca-central-1 (Canada)\n"
                    "E outras..."
                )
            else:
                return False, f"✗ ERRO ao acessar Bedrock: {error_code} - {e}"

        except Exception as e:
            return False, f"✗ ERRO inesperado ao acessar Bedrock: {e}"

    def verificar_modelos_habilitados(
        self,
        modelos_necessarios: List[str]
    ) -> Tuple[bool, str]:
        """
        Verifica se modelos específicos estão habilitados

        Args:
            modelos_necessarios: Lista de model IDs para verificar

        Returns:
            Tupla (sucesso: bool, mensagem: str)
        """
        try:
            bedrock = boto3.client('bedrock', region_name=self.region_name)
            response = bedrock.list_foundation_models()

            modelos_disponiveis = [
                model['modelId']
                for model in response.get('modelSummaries', [])
            ]

            modelos_faltando = []
            modelos_ok = []

            for modelo in modelos_necessarios:
                # Verifica se o modelo está disponível (pode ter sufixo de versão)
                modelo_encontrado = False
                for modelo_disp in modelos_disponiveis:
                    if modelo in modelo_disp or modelo_disp.startswith(modelo):
                        modelos_ok.append(modelo)
                        modelo_encontrado = True
                        break

                if not modelo_encontrado:
                    modelos_faltando.append(modelo)

            if modelos_faltando:
                msg = "⚠ AVISO: Alguns modelos podem não estar habilitados:\n"
                for modelo in modelos_faltando:
                    msg += f"  - {modelo}\n"
                msg += "\nPara habilitar modelos:\n"
                msg += "1. Acesse: https://console.aws.amazon.com/bedrock/\n"
                msg += "2. Vá em 'Model access' no menu lateral\n"
                msg += "3. Clique em 'Manage model access'\n"
                msg += "4. Selecione os modelos necessários\n"
                msg += "5. Clique em 'Save changes'\n"
                msg += "6. Aguarde alguns minutos para ativação\n"

                if modelos_ok:
                    msg += f"\nModelos OK: {len(modelos_ok)}/{len(modelos_necessarios)}"

                return False, msg
            else:
                return True, f"✓ Todos os {len(modelos_necessarios)} modelos estão disponíveis!"

        except Exception as e:
            return False, f"✗ ERRO ao verificar modelos: {e}"

    def validar_completo(
        self,
        modelos_necessarios: Optional[List[str]] = None
    ) -> bool:
        """
        Executa validação completa

        Args:
            modelos_necessarios: Lista opcional de modelos para verificar

        Returns:
            True se tudo está OK, False caso contrário
        """
        print("=" * 80)
        print("VALIDANDO CONFIGURAÇÃO AWS BEDROCK")
        print("=" * 80)
        print()

        # 1. Validar credenciais
        print("1. Verificando credenciais AWS...")
        sucesso, mensagem = self.validar_credenciais()
        print(f"   {mensagem}")

        if not sucesso:
            print("\n" + "=" * 80)
            print("VALIDAÇÃO FALHOU - Configure suas credenciais AWS")
            print("=" * 80)
            return False

        print()

        # 2. Validar acesso ao Bedrock
        print("2. Verificando acesso ao Bedrock...")
        sucesso, mensagem = self.validar_acesso_bedrock()
        print(f"   {mensagem}")

        if not sucesso:
            print("\n" + "=" * 80)
            print("VALIDAÇÃO FALHOU - Verifique permissões do Bedrock")
            print("=" * 80)
            return False

        print()

        # 3. Verificar modelos (se especificado)
        if modelos_necessarios:
            print("3. Verificando modelos necessários...")
            sucesso, mensagem = self.verificar_modelos_habilitados(modelos_necessarios)
            print(f"   {mensagem}")

            if not sucesso:
                print("\n" + "=" * 80)
                print("VALIDAÇÃO PARCIAL - Alguns modelos podem não funcionar")
                print("=" * 80)

                # Pergunta se deseja continuar
                try:
                    resposta = input("\nDeseja continuar mesmo assim? (s/N): ").strip().lower()
                    if resposta != 's':
                        print("Execução cancelada pelo usuário.")
                        return False
                except (EOFError, KeyboardInterrupt):
                    print("\nExecução cancelada.")
                    return False

            print()

        print("=" * 80)
        print("✓ VALIDAÇÃO CONCLUÍDA COM SUCESSO!")
        print("=" * 80)
        print()

        return True


def validar_antes_de_executar(
    region_name: str = "us-east-1",
    modelos: Optional[List[str]] = None
) -> bool:
    """
    Função helper para validar antes de executar scripts

    Args:
        region_name: Região AWS
        modelos: Lista opcional de modelos necessários

    Returns:
        True se pode executar, False caso contrário
    """
    validator = AWSValidator(region_name=region_name)
    return validator.validar_completo(modelos_necessarios=modelos)


# ============================================================================
# LISTAS DE MODELOS POR CATEGORIA
# ============================================================================

MODELOS_EMBEDDING = [
    "amazon.titan-embed-text-v2:0",
    "amazon.titan-embed-text-v1",
    "cohere.embed-english-v3",
    "cohere.embed-multilingual-v3",
    "cohere.embed-v4:0"
]

MODELOS_RERANK = [
    "cohere.rerank-v3-5:0"
]

MODELOS_LLM = [
    "anthropic.claude-3-haiku-20240307-v1:0",
    "anthropic.claude-3-sonnet-20240229-v1:0",
    "mistral.mistral-7b-instruct-v0:2",
    "meta.llama3-8b-instruct-v1:0",
    "amazon.titan-text-express-v1"
]

MODELOS_TODOS = MODELOS_EMBEDDING + MODELOS_RERANK + MODELOS_LLM


def listar_modelos_com_status(region_name: str = "us-east-1"):
    """
    Lista todos os modelos e seus status de disponibilidade

    Args:
        region_name: Região AWS para verificar
    """
    try:
        bedrock = boto3.client('bedrock', region_name=region_name)
        response = bedrock.list_foundation_models()

        modelos_disponiveis = [
            model['modelId']
            for model in response.get('modelSummaries', [])
        ]

        print("\n" + "=" * 80)
        print(f"MODELOS BEDROCK - Região: {region_name}")
        print("=" * 80)

        print("\n📊 MODELOS DE EMBEDDING:")
        print("-" * 80)
        for modelo in MODELOS_EMBEDDING:
            # Verifica se o modelo está disponível
            disponivel = False
            for modelo_disp in modelos_disponiveis:
                if modelo in modelo_disp or modelo_disp.startswith(modelo):
                    disponivel = True
                    break

            status = "✅ DISPONÍVEL" if disponivel else "❌ NÃO DISPONÍVEL"
            print(f"  {status:20} | {modelo}")

        print("\n📊 MODELOS DE RERANK:")
        print("-" * 80)
        for modelo in MODELOS_RERANK:
            # Verifica se o modelo está disponível
            disponivel = False
            for modelo_disp in modelos_disponiveis:
                if modelo in modelo_disp or modelo_disp.startswith(modelo):
                    disponivel = True
                    break

            status = "✅ DISPONÍVEL" if disponivel else "❌ NÃO DISPONÍVEL"
            print(f"  {status:20} | {modelo}")

        print("\n🤖 MODELOS DE LLM:")
        print("-" * 80)
        for modelo in MODELOS_LLM:
            # Verifica se o modelo está disponível
            disponivel = False
            for modelo_disp in modelos_disponiveis:
                if modelo in modelo_disp or modelo_disp.startswith(modelo):
                    disponivel = True
                    break

            status = "✅ DISPONÍVEL" if disponivel else "❌ NÃO DISPONÍVEL"
            print(f"  {status:20} | {modelo}")

        print("\n" + "=" * 80)

        # Resumo
        total = len(MODELOS_TODOS)
        disponiveis = sum(
            1 for modelo in MODELOS_TODOS
            if any(modelo in md or md.startswith(modelo) for md in modelos_disponiveis)
        )

        print(f"\n📈 RESUMO: {disponiveis}/{total} modelos disponíveis")
        print("=" * 80 + "\n")

    except ClientError as e:
        print(f"\n✗ ERRO ao listar modelos: {e}")
        print("Certifique-se de que suas credenciais AWS estão configuradas.\n")
    except Exception as e:
        print(f"\n✗ ERRO inesperado: {e}\n")


if __name__ == "__main__":
    """Teste standalone do validador"""
    import sys

    # Verifica se o usuário quer listar os modelos
    if len(sys.argv) > 1 and sys.argv[1] in ["--list", "-l", "list"]:
        region = sys.argv[2] if len(sys.argv) > 2 else "us-east-1"
        listar_modelos_com_status(region_name=region)
        sys.exit(0)

    region = sys.argv[1] if len(sys.argv) > 1 else "us-east-1"

    print(f"Testando validação para região: {region}\n")

    validator = AWSValidator(region_name=region)

    if validator.validar_completo(modelos_necessarios=MODELOS_TODOS):
        print("\n✓ Tudo pronto para usar os exemplos!")
        print("\n💡 Dica: Execute 'python aws_validator.py --list' para ver status dos modelos")
        sys.exit(0)
    else:
        print("\n✗ Por favor, resolva os problemas acima antes de continuar.")
        sys.exit(1)
