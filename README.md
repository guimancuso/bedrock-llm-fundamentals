# Bedrock LLM Fundamentals

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![AWS Bedrock](https://img.shields.io/badge/AWS-Bedrock-orange.svg)](https://aws.amazon.com/bedrock/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Multilingual](https://img.shields.io/badge/languages-3-green.svg)](README.md)

> A complete multilingual guide to Large Language Model fundamentals using Amazon Bedrock

## 📖 About This Repository

This repository provides a comprehensive, hands-on learning path for understanding the core concepts behind Large Language Models (LLMs). Rather than being just a collection of isolated examples, this is a **structured educational journey** that takes you from basic prompt engineering to building complete RAG (Retrieval-Augmented Generation) systems.

### What Makes This Repository Special?

🌍 **True Multilingual Support**: All examples are fully implemented in **Portuguese (BR)**, **English (US)**, and **Spanish (LATAM)** - not just translated, but adapted with culturally relevant examples and explanations.

🎓 **Progressive Learning**: The examples build upon each other, following a logical learning path:
1. **Prompt Engineering** - Learn how to communicate effectively with LLMs
2. **Tokenization** - Understand how text is processed by models
3. **Embeddings** - Master semantic representations and similarity
4. **Reranking** - Improve retrieval quality in your applications
5. **RAG Pipeline** - Combine everything into production-ready systems

💰 **Production-Ready**: All examples include cost optimization strategies, security best practices, and real AWS Bedrock integration - not just toy examples.

🛠️ **Practical Focus**: Every concept includes working code, detailed explanations, and real-world use cases you can adapt immediately.

## 📁 Project Structure

```
bedrock-llm-fundamentals/
├── utils/              # Utility modules
│   ├── __init__.py
│   └── aws_validator.py    # AWS credentials validator
├── português/          # Portuguese (Brazil) - Complete examples
├── english/            # English (US) - Complete examples
└── español/            # Spanish (LATAM) - Complete examples
```

## 🌍 Available Languages

All 5 examples are available in three languages:

### 🇧🇷 Português (Portuguese - Brazil)
```bash
cd português/
uv run 01_engenharia_de_prompts.py
```

### 🇺🇸 English (English - United States)
```bash
cd english/
uv run 01_prompt_engineering.py
```

### 🇪🇸 Español (Spanish - Latin America)
```bash
cd español/
uv run 01_ingenieria_de_prompts.py
```

## 📚 Examples Included

Each language folder contains 5 complete examples:

### 🇧🇷 Português
1. **01_engenharia_de_prompts.py** - Técnicas de Engenharia de Prompts
2. **02_tokenizacao_llm.py** - Tokenização em LLMs
3. **03_embedding_basico.py** - Embeddings Básicos
4. **04_rerank_basico.py** - Rerank Básico
5. **05_pipeline_rag.py** - Pipeline RAG Completo

### 🇺🇸 English
1. **01_prompt_engineering.py** - Prompt Engineering Techniques
2. **02_llm_tokenization.py** - LLM Tokenization
3. **03_basic_embedding.py** - Basic Embeddings
4. **04_basic_rerank.py** - Basic Reranking
5. **05_rag_pipeline.py** - Complete RAG Pipeline

### 🇪🇸 Español
1. **01_ingenieria_de_prompts.py** - Técnicas de Ingeniería de Prompts
2. **02_tokenizacion_llm.py** - Tokenización en LLMs
3. **03_embedding_basico.py** - Embeddings Básicos
4. **04_rerank_basico.py** - Rerank Básico
5. **05_pipeline_rag.py** - Pipeline RAG Completo

### Features in all examples:
- Basic prompt structure
- Advanced techniques (few-shot, chain-of-thought, role-playing)
- Strategy comparison
- Multilingual support
- Security best practices
- Price optimization

## 🚀 Getting Started

### Prerequisites

1. AWS Account with Bedrock access
2. Python 3.8+
3. AWS credentials configured
4. UV package manager ([installation guide](https://docs.astral.sh/uv/getting-started/installation/))

### Installation

```bash
# Install dependencies using uv
uv sync
```

### Configure AWS Credentials

Create a `.env` file or set environment variables:

```bash
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_DEFAULT_REGION="us-east-1"
```

### Test Your Setup

Validate your AWS credentials and Bedrock access:

```bash
# Test credentials and list available models
uv run -m utils.aws_validator --list

# Or run full validation
uv run -m utils.aws_validator
```

## 🤖 Models Used

- **Claude 3 Haiku** - Fast responses, classification
- **Claude 3 Sonnet** - Balanced quality and speed
- **Titan Embeddings V2** - Text embeddings (256 dimensions)
- **Cohere Rerank 3.5** - Document reranking
- **Mistral 7B** - Open source alternative
- **Llama 3 8B** - Meta's language model
- **Amazon Titan Express** - Low-cost option

## 📖 Documentation

Each example includes:
- Detailed comments in the respective language
- Step-by-step explanations
- Best practices
- Real-world use cases
- Cost optimization tips

## 🔧 Requirements

- AWS Bedrock access in `us-east-1` region
- Enabled models in Bedrock console
- Valid AWS credentials with Bedrock permissions

## 💡 Tips

- Start with example 01 to understand prompt engineering
- Use `uv run -m utils.aws_validator --list` to check model availability
- Test your credentials before running examples
- All examples include automatic credential validation
- Review costs before running in production

## 🔍 AWS Validator Utility

The `utils/aws_validator.py` module provides comprehensive validation:

```bash
# List all models and their availability status
uv run -m utils.aws_validator --list

# Full validation (credentials + Bedrock access + models)
uv run -m utils.aws_validator

# Specify a different region
uv run -m utils.aws_validator us-west-2
```

**Features:**
- ✅ Validates AWS credentials
- ✅ Checks Bedrock service access
- ✅ Verifies model availability
- ✅ Provides detailed error messages
- ✅ Lists all embedding, rerank, and LLM models
- ✅ Automatically validates before running examples

## 🌟 Features

✅ Complete multilingual support (Portuguese, English, Spanish)
✅ Production-ready code examples
✅ Cost optimization strategies
✅ Security best practices
✅ Real AWS Bedrock integration
✅ Interactive demonstrations
✅ Automatic credential validation
✅ Organized utility modules

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
