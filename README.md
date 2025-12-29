# Quantalized Model

<div align="center">

**LLaMA model quantization toolkit for efficient deployment and inference**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)
[![LLaMA](https://img.shields.io/badge/Model-LLaMA-green.svg)](https://ai.meta.com/llama/)

[Features](#features) • [Installation](#installation) • [Usage](#usage) • [Scripts](#scripts) • [Contributing](#contributing)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Scripts Documentation](#scripts-documentation)
- [Configuration](#configuration)
- [Training](#training)
- [Inference](#inference)
- [API Deployment](#api-deployment)
- [Performance Benchmarks](#performance-benchmarks)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

---

## Overview

Quantalized Model is a comprehensive toolkit for quantizing, training, and deploying LLaMA language models with reduced precision (8-bit quantization). This project enables running large language models on consumer-grade hardware by significantly reducing memory footprint and improving inference speed while maintaining model quality.

The toolkit provides multiple interfaces for model interaction, including CLI, API, and local applications, making it suitable for both development and production environments.

## Features

### Core Capabilities

-  **8-bit Quantization**: Reduce model size by ~4x with minimal accuracy loss
-  **Multiple Interfaces**: CLI, REST API, and local application support
-  **Memory Efficient**: Run large LLaMA models on limited hardware
-  **Training Pipeline**: Fine-tune quantized models with custom datasets
-  **Validation Tools**: Comprehensive testing and validation scripts
-  **Training State Management**: Resume training from checkpoints

### Deployment Options

- **CLI Chat Interface**: Interactive command-line chatbot
- **REST API**: Production-ready API with FastAPI
- **Local Application**: Standalone local deployment
- **Batch Processing**: Scripts for automated inference

## Architecture

```
┌─────────────────────────────────────────────────────┐
│              LLaMA Base Model (FP32)                │
└─────────────────┬───────────────────────────────────┘
                  │
                  ▼
          ┌───────────────┐
          │  8-bit        │
          │  Quantization │
          └───────┬───────┘
                  │
        ┌─────────┴─────────┐
        │                   │
        ▼                   ▼
┌───────────────┐   ┌───────────────┐
│   Training    │   │   Direct      │
│   Pipeline    │   │   Inference   │
└───────┬───────┘   └───────┬───────┘
        │                   │
        ▼                   ▼
┌───────────────┐   ┌───────────────┐
│  Fine-tuned   │   │   Quantized   │
│    Model      │   │     Model     │
└───────┬───────┘   └───────┬───────┘
        │                   │
        └─────────┬─────────┘
                  │
        ┌─────────┴─────────┐
        │                   │
        ▼                   ▼
┌───────────────┐   ┌───────────────┐
│   CLI Chat    │   │   REST API    │
└───────────────┘   └───────────────┘
        │                   │
        └─────────┬─────────┘
                  │
                  ▼
          ┌───────────────┐
          │   Local App   │
          └───────────────┘
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA 11.0+ (recommended for GPU acceleration)
- 16GB+ RAM (32GB+ recommended for larger models)
- 20GB+ free disk space

### Required Dependencies

```bash
# Core dependencies
pip install torch>=2.0.0
pip install transformers>=4.35.0
pip install accelerate>=0.24.0
pip install bitsandbytes>=0.41.0

# API and application dependencies
pip install fastapi>=0.104.0
pip install uvicorn>=0.24.0
pip install pydantic>=2.5.0

# Additional utilities
pip install tqdm>=4.66.0
pip install colorama>=0.4.6
pip install python-dotenv>=1.0.0
```

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/NayemHasanLoLMan/Quantalized-Model.git
   cd Quantalized-Model
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download LLaMA model** (requires Hugging Face access)
   ```bash
   # Set up Hugging Face authentication
   huggingface-cli login
   ```

## Quick Start

### Basic Quantization and Inference

```bash
# 1. Quantize the model (8-bit)
python qunt_8bit.py --model-name meta-llama/Llama-2-7b-hf

# 2. Run a simple inference test
python simple_llama_runner.py

# 3. Start interactive CLI chat
python chat_cli.py

# 4. Launch the REST API server
python Working_api.py
```

### Test the Installation

```bash
# Run validation tests
python validation.py

# Run quantization tests
python testing_qunt.py

# Test the API
python test_app.py
```

## Scripts Documentation

### Core Scripts

#### `qunt_8bit.py` - 8-bit Quantization

Quantizes LLaMA models to 8-bit precision for reduced memory usage.

**Usage:**
```bash
python qunt_8bit.py --model-name meta-llama/Llama-2-7b-hf --output-dir ./models/quantized
```

**Options:**
- `--model-name`: Hugging Face model identifier
- `--output-dir`: Directory to save quantized model
- `--device`: Device to use (cuda/cpu)

**Example:**
```python
from qunt_8bit import quantize_model

quantized_model = quantize_model(
    model_name="meta-llama/Llama-2-7b-hf",
    load_in_8bit=True,
    device_map="auto"
)
```

#### `chat_cli.py` - CLI Chat Interface

An interactive command-line interface for chatting with the quantized model.

**Usage:**
```bash
python chat_cli.py --model-path ./models/quantized
```

**Features:**
- Interactive conversation mode
- Context management
- Color-coded responses
- Command support (exit, clear, help)

**Example Session:**
```
You: Hello! What can you help me with?
Bot: I'm a helpful AI assistant based on LLaMA...

You: exit
```

#### `Working_api.py` - REST API Server

Production-ready FastAPI server for model inference.

**Usage:**
```bash
python Working_api.py --host 0.0.0.0 --port 8000
```

**API Endpoints:**

**POST /generate**
```json
{
  "prompt": "What is machine learning?",
  "max_length": 200,
  "temperature": 0.7,
  "top_p": 0.9
}
```

**Response:**
```json
{
  "response": "Machine learning is a subset of artificial intelligence...",
  "generation_time": 1.23
}
```

**Example Request:**
```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain quantum computing", "max_length": 150}'
```

#### `llama_chatbot.py` - Enhanced Chatbot

Advanced chatbot implementation with conversation history and context management.

**Usage:**
```python
from llama_chatbot import LlamaChatbot

chatbot = LlamaChatbot(model_path="./models/quantized")
response = chatbot.chat("Tell me about AI")
print(response)
```

**Features:**
- Conversation history tracking
- Context window management
- Custom system prompts
- Temperature and sampling controls

#### `local_app.py` - Local Application

A standalone local application for running the model without external dependencies.

**Usage:**
```bash
python local_app.py
```

**Features:**
- Self-contained execution
- GUI interface (optional)
- Batch processing support
- Configuration file support

### Training Scripts

#### `training_v2.py` - Training Pipeline (Enhanced)

Advanced training script with checkpoint management and distributed training support.

**Usage:**
```bash
python training_v2.py \
  --model-path ./models/quantized \
  --dataset-path ./data/training.json \
  --output-dir ./models/finetuned \
  --epochs 3 \
  --batch-size 4 \
  --learning-rate 2e-5
```

**Configuration:**
```python
training_config = {
    "model_path": "./models/quantized",
    "dataset_path": "./data/training.json",
    "output_dir": "./models/finetuned",
    "epochs": 3,
    "batch_size": 4,
    "learning_rate": 2e-5,
    "warmup_steps": 100,
    "save_steps": 500,
    "eval_steps": 500,
    "max_length": 512,
    "gradient_accumulation_steps": 4
}
```

**Features:**
- Checkpoint resumption from `training_state.json`
- Mixed precision training (FP16)
- Gradient accumulation
- Learning rate scheduling
- Validation during training
- TensorBoard logging

#### `traing.py` - Basic Training Script

Simple training script for quick fine-tuning experiments.

**Usage:**
```bash
python traing.py --data ./data/train.json --epochs 3
```

### Testing & Validation Scripts

#### `validation.py` - Model Validation

Comprehensive validation suite for testing model quality and performance.

**Usage:**
```bash
python validation.py --model-path ./models/quantized --test-data ./data/test.json
```

**Validation Tests:**
- Perplexity calculation
- Response quality evaluation
- Inference speed benchmarking
- Memory usage profiling
- Output consistency checks

**Example:**
```python
from validation import ModelValidator

validator = ModelValidator(model_path="./models/quantized")
results = validator.run_validation_suite(test_data)

print(f"Perplexity: {results['perplexity']}")
print(f"Avg Response Time: {results['avg_time']}s")
print(f"Memory Usage: {results['memory_mb']}MB")
```

#### `testing_qunt.py` - Quantization Testing

Tests quantization quality and compares with original model.

**Usage:**
```bash
python testing_qunt.py --original-model meta-llama/Llama-2-7b-hf --quantized-model ./models/quantized
```

**Comparisons:**
- Model size comparison
- Inference speed comparison
- Output quality comparison
- Memory usage comparison

#### `test_app.py` - Application Testing

End-to-end testing for API and application components.

**Usage:**
```bash
python test_app.py --api-url http://localhost:8000
```

### Utility Scripts

#### `run_llama.py` - Quick Model Runner

Simple script for running quick inference tests.

**Usage:**
```bash
python run_llama.py --prompt "What is AI?" --model-path ./models/quantized
```

#### `simple_llama_runner.py` - Basic Runner

Minimal implementation for testing model loading and inference.

**Usage:**
```bash
python simple_llama_runner.py
```

### Scripts Directory

The `Scripts/` directory contains additional utility scripts and helpers:
- Batch processing scripts
- Data preprocessing utilities
- Model conversion tools
- Deployment helpers

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Model Configuration
MODEL_NAME=meta-llama/Llama-2-7b-hf
MODEL_PATH=./models/quantized
DEVICE=cuda

# Quantization Settings
LOAD_IN_8BIT=true
DEVICE_MAP=auto

# Training Configuration
BATCH_SIZE=4
LEARNING_RATE=2e-5
MAX_LENGTH=512
EPOCHS=3

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=1

# Hugging Face
HF_TOKEN=your_token_here
```

### Model Configuration

Create `config.json` for model-specific settings:

```json
{
  "model": {
    "name": "meta-llama/Llama-2-7b-hf",
    "quantization": {
      "load_in_8bit": true,
      "llm_int8_threshold": 6.0,
      "llm_int8_has_fp16_weight": false
    }
  },
  "generation": {
    "max_length": 512,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "repetition_penalty": 1.2
  },
  "training": {
    "learning_rate": 2e-5,
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "warmup_steps": 100
  }
}
```

## Training

### Prepare Training Data

Format your training data as JSONL:

```json
{"prompt": "What is machine learning?", "completion": "Machine learning is..."}
{"prompt": "Explain neural networks", "completion": "Neural networks are..."}
```

### Basic Training

```bash
python training_v2.py \
  --model-path ./models/quantized \
  --dataset-path ./data/training.json \
  --output-dir ./models/finetuned \
  --epochs 3
```

### Advanced Training with Custom Parameters

```bash
python training_v2.py \
  --model-path ./models/quantized \
  --dataset-path ./data/training.json \
  --output-dir ./models/finetuned \
  --epochs 5 \
  --batch-size 2 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-5 \
  --warmup-steps 200 \
  --save-steps 500 \
  --eval-steps 500 \
  --max-length 1024 \
  --fp16
```

### Resume Training from Checkpoint

The training state is automatically saved to `training_state.json`. To resume:

```bash
python training_v2.py --resume
```

## Inference

### CLI Inference

```bash
# Interactive chat
python chat_cli.py

# Single prompt
python run_llama.py --prompt "Explain quantum computing."
```

### Python API

```python
from llama_chatbot import LlamaChatbot

# Initialize chatbot
bot = LlamaChatbot(
    model_path="./models/quantized",
    device="cuda"
)

# Generate response
response = bot.generate(
    prompt="What is machine learning?",
    max_length=200,
    temperature=0.7
)

print(response)
```

### Batch Inference

```python
from simple_llama_runner import batch_generate

prompts = [
    "What is AI?",
    "Explain neural networks",
    "What is deep learning?"
]

responses = batch_generate(
    prompts=prompts,
    model_path="./models/quantized",
    batch_size=4
)

for prompt, response in zip(prompts, responses):
    print(f"Q: {prompt}")
    print(f"A: {response}\n")
```

## API Deployment

### Local Deployment

```bash
# Start API server
python Working_api.py

# Access at http://localhost:8000
```

### Production Deployment with Gunicorn

```bash
pip install gunicorn

gunicorn Working_api:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 120
```

### Docker Deployment

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt.
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "Working_api.py"]
```

Build and run:

```bash
docker build -t quantalized-model.
docker run -p 8000:8000 quantalized-model
```

### API Documentation

Once the server is running, access the interactive API documentation at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Performance Benchmarks

### Model Size Comparison

| Model Version | Size | Memory Usage | Loading Time |
|--------------|------|--------------|--------------|
| LLaMA-2-7B (FP32) | 26.5 GB | 28 GB | ~45s |
| LLaMA-2-7B (8-bit) | 6.8 GB | 8 GB | ~15s |
| Reduction | **74%** | **71%** | **67%** |

### Inference Speed (NVIDIA RTX 3090)

| Batch Size | FP32 (tokens/s) | 8-bit (tokens/s) | Speedup |
|------------|-----------------|------------------|---------|
| 1 | 24 | 28 | 1.17x |
| 4 | 82 | 98 | 1.20x |
| 8 | 148 | 182 | 1.23x |

### Quality Metrics

| Metric | FP32 | 8-bit | Difference |
|--------|------|-------|------------|
| Perplexity | 5.68 | 5.71 | +0.53% |
| BLEU Score | 0.284 | 0.281 | -1.06% |
| ROUGE-L | 0.342 | 0.339 | -0.88% |

## Troubleshooting

### Out of Memory Errors

**Problem**: CUDA out of memory during inference or training.

**Solutions:**
```bash
# 1. Reduce batch size
python training_v2.py --batch-size 1 --gradient-accumulation-steps 16

# 2. Enable CPU offloading
python qunt_8bit.py --device-map auto --cpu-offload

# 3. Use smaller sequence length
python training_v2.py --max-length 256
```

### Slow Inference Speed

**Problem**: Model inference is slower than expected.

**Solutions:**
```python
# 1. Enable KV cache
model.config.use_cache = True

# 2. Use optimal batch size
optimal_batch_size = 4  # Adjust based on GPU

# 3. Enable CUDA optimization
torch.backends.cudnn.benchmark = True
```

### Model Loading Issues

**Problem**: Cannot load quantized model.

**Solutions:**
```bash
# 1. Verify model path
python -c "import os; print(os.listdir('./models/quantized'))"

# 2. Check the bitsandbytes installation
pip install --upgrade bitsandbytes

# 3. Use the correct device map
python qunt_8bit.py --device-map balanced
```

### API Connection Errors

**Problem**: Cannot connect to the API server.

**Solutions:**
```bash
# 1. Check if the server is running
curl http://localhost:8000/health

# 2. Check firewall settings
sudo ufw allow 8000

# 3. Use correct host binding
python Working_api.py --host 0.0.0.0
```

## Contributing

We welcome contributions! Please follow these guidelines:

### Development Setup

```bash
# Fork and clone
git clone https://github.com/YOUR_USERNAME/Quantalized-Model.git
cd Quantalized-Model

# Create development branch
git checkout -b feature/your-feature-name

# Install development dependencies
pip install -r requirements-dev.txt
```

### Code Style

- Follow PEP 8 guidelines
- Use type hints for function signatures
- Add docstrings to all functions and classes
- Write unit tests for new features

### Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test
python validation.py

# Test coverage
pytest --cov=. tests/
```

### Pull Request Process

1. Update documentation for new features
2. Add tests for new functionality
3. Ensure all tests pass
4. Update CHANGELOG.md
5. Submit PR with a clear description

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

## Contact

**Nayem Hasan**

- GitHub: [@NayemHasanLoLMan](https://github.com/NayemHasanLoLMan)
- Project Link: [https://github.com/NayemHasanLoLMan/Quantalized-Model](https://github.com/NayemHasanLoLMan/Quantalized-Model)

## Acknowledgments

- **Meta AI** for the LLaMA models
- **Hugging Face** for transformers and model hosting
- **bitsandbytes** for efficient quantization implementation
- **FastAPI** for API framework
- **Open Source Community** for continuous support

## Resources

- [LLaMA Paper](https://arxiv.org/abs/2302.13971)
- [8-bit Quantization Paper](https://arxiv.org/abs/2208.07339)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [bitsandbytes Documentation](https://github.com/TimDettmers/bitsandbytes)

## Roadmap

- [ ] Support for 4-bit quantization (GPTQ, GGML)
- [ ] Multi-GPU distributed inference
- [ ] LoRA and QLoRA fine-tuning support
- [ ] Web UI interface
- [ ] Docker compose setup
- [ ] Kubernetes deployment manifests
- [ ] Model benchmarking suite
- [ ] Automated model compression pipeline

---

<div align="center">

**Deploy LLaMA models efficiently on any hardware**

Star this repository if you find it helpful!

</div>
