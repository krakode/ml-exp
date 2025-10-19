# Financial NLP Router - Mistral 7B LoRA Fine-tuning Pipeline

A specialized Vertex AI pipeline for fine-tuning Mistral 7B models to act as a **financial NLP router** that classifies financial queries and generates structured JSON tool calls.

## Overview

This pipeline fine-tunes Mistral 7B to function as a **financial NLP router** that:

### **Purpose**
- **Classifies financial queries** into specific tool categories
- **Generates structured JSON responses** with appropriate tool calls and arguments
- **Handles edge cases** like unsupported queries (financial advice, unrelated questions)

### **Model Capabilities**
The trained model acts as an intelligent router for financial applications, capable of:
- **Expense categorization** by date ranges and spending categories (groceries, restaurants, etc.)
- **Total spending calculations** across different time periods
- **Merchant-specific analysis** (spending at specific stores/services)
- **Income/refund tracking** with directional classification (IN/OUT)
- **Graceful fallback** for unsupported or non-financial queries

### **Implementation**
- **LoRA**: Efficient fine-tuning with reduced computational requirements
- **Vertex AI Pipelines**: Scalable ML workflow orchestration
- **Kubeflow Pipelines**: Container-based ML components
- **Custom Training Jobs**: GPU-accelerated training on Google Cloud
- **Structured Output**: Enforces `<json>...</json>` formatted responses

## Quick Start

### Prerequisites

1. **Google Cloud Setup**:
   - GCP project with Vertex AI API enabled
   - Service account with necessary permissions
   - Cloud Storage bucket for pipeline artifacts
   - Container registry access

2. **Dependencies**:
   ```bash
   pip install google-cloud-aiplatform kfp google-cloud-pipeline-components
   ```

### Configuration

1. Copy the example environment file:
   ```bash
   cp .env.example .env
   ```

2. Update `.env` with your configuration:
   ```bash
   # Required
   CONTAINER_IMAGE=your-registry/mistral-training:latest
   PROJECT_ID=your-gcp-project
   SERVICE_ACCOUNT=your-sa@project.iam.gserviceaccount.com
   GCS_BUCKET=your-bucket
   HUGGINGFACE_TOKEN=your-hf-token
   ```

### Building the Container

1. **Build the training container**:
   ```bash
   # Download PyTorch CUDA wheel (adjust version as needed)
   wget https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-linux_x86_64.whl \
        -O components/general/torch-2.6.0+cu124-cp312-cp312-linux_x86_64.whl

   # Build and push container
   cd components/general
   docker build -t your-registry/mistral-training:latest .
   docker push your-registry/mistral-training:latest
   ```

### Running the Pipeline

1. **Compile the pipeline**:
   ```bash
   python pipelines/training_pipeline.py
   ```

2. **Submit to Vertex AI**:
   ```bash
   python run/run_pipeline.py \
     --display-name "mistral-training-$(date +%Y%m%d)" \
     --gcs-bucket your-bucket \
     --project your-project \
     --location us-central1 \
     --service-account your-sa@project.iam.gserviceaccount.com
   ```

## Architecture

### Pipeline Components

1. **Extract Component** (`extract.py`):
   - Loads JSONL training data containing financial query/response pairs
   - Validates data format and structure
   - Outputs dataset artifact for training

2. **Train Component** (`train.py`):
   - Performs LoRA fine-tuning on Mistral 7B-Instruct-v0.3
   - Uses specialized `StructuredSFTDataset` for JSON-formatted outputs
   - Validates JSON blocks in training data (optional)
   - Outputs trained model and checkpoints

### Training Data Format

The pipeline expects JSONL files with financial query examples:

```json
{"input": "How much did I spend on groceries last month?", "output": "<json>\n{\"tool\":\"get_categories\",\"arguments\":{\"date_expression\":\"last month\",\"categories\":[\"GROCERIES\"],\"direction\":\"OUT\"}}\n</json>"}
{"input": "Total spend this week please", "output": "<json>\n{\"tool\":\"get_total_spend\",\"arguments\":{\"date_expression\":\"this week\"}}\n</json>"}
```

### Available Tools

The model is trained to route queries to these financial tools:

1. **`get_categories`**: Expense analysis by category and time period
   - Categories: GROCERIES, RESTAURANTS, ENTERTAINMENT, TRANSPORT, UTILITIES, RENT, HEALTH, SHOPPING, TRAVEL, OTHER
   - Direction: IN (income/refunds) or OUT (expenses)

2. **`get_total_spend`**: Total spending calculations for time periods

3. **`get_merchants`**: Spending analysis for specific merchants/stores

4. **`handle_unsupported_queries`**: Graceful handling of:
   - FINANCIAL_ADVICE: Investment tips, budgeting advice
   - UNCLASSIFIABLE: Non-financial queries

### Configuration Options

The pipeline supports various configuration options through the `Config` class:

```python
# Training parameters
num_epochs: int = 2
batch_size: int = 2
learning_rate: float = 2e-6
num_samples: int = 50  # Limit training samples (None for all)

# Model parameters
model_name: str = "mistralai/Mistral-7B-Instruct-v0.3"
max_length: int = 512
use_4bit: bool = True  # 4-bit quantization for memory efficiency

# LoRA parameters
lora_r: int = 16
lora_alpha: int = 32
lora_dropout: float = 0.1

# System prompt (defines the financial NLP router behavior)
system_prompt: str = """You are a financial NLP router.
Reply with ONLY a JSON object inside <json>...</json> (no other text).
Choose exactly one tool and provide its arguments..."""
```

Override defaults by passing JSON to the pipeline:
```bash
python run/run_pipeline.py ... --overrides-json '{"num_epochs": 5, "learning_rate": 1e-5}'
```

### Configurable Components
- **Container Images**: Set via `CONTAINER_IMAGE` environment variable
- **Base Images**: Dockerfile uses `BASE_IMAGE` build arg
- **Network Configuration**: Optional network and IP range settings

## Customization

### Custom Base Images

To use a different base image:
```bash
docker build --build-arg BASE_IMAGE=your-custom-cuda-image:latest -t your-registry/mistral-training .
```

### Private Networks

For private GCP environments:
```bash
python run/run_pipeline.py ... \
  --network "projects/your-project/global/networks/your-network" \
  --reserved-ip-ranges "your-private-range"
```

### Custom Financial Datasets

To train on your own financial data:

1. **Prepare JSONL format**: Create training data with `input` (user query) and `output` (JSON tool call) fields
2. **Update data path**: Modify `extract.py` line 39 to point to your dataset
3. **Extend tools**: Add new financial tools to the system prompt in `config.py`
4. **Validate data**: Enable `validate_json_block=True` in `train.py` to ensure well-formed JSON outputs

### Required GCP Permissions

Your service account needs:
- `aiplatform.jobs.create`
- `storage.objects.create`
- `storage.objects.get`
- `secretmanager.versions.access` (for HF token)
