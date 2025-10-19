#!/usr/bin/env bash

# Example script for running the Mistral fine-tuning pipeline
# This replaces the work-specific run.sh with a generic version

set -euo pipefail

# Load environment variables
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | xargs)
fi

# Check required environment variables
: "${CONTAINER_IMAGE:?Need to set CONTAINER_IMAGE}"
: "${PROJECT_ID:?Need to set PROJECT_ID}"
: "${SERVICE_ACCOUNT:?Need to set SERVICE_ACCOUNT}"
: "${GCS_BUCKET:?Need to set GCS_BUCKET}"

# Default values
LOCATION=${LOCATION:-"us-central1"}
PIPELINE_NAME=${PIPELINE_DISPLAY_NAME:-"mistral-training-$(date +%Y%m%d-%H%M%S)"}

echo "Building and pushing container..."
# Build the container (customize as needed)
cd components/general
docker build -t "${CONTAINER_IMAGE}" .
docker push "${CONTAINER_IMAGE}"
cd ../..

echo "Compiling pipeline..."
# Compile the pipeline
python3 pipelines/training_pipeline.py

echo "Running pipeline: ${PIPELINE_NAME}"
# Build the command
CMD="python3 run/run_pipeline.py \
    --display-name \"${PIPELINE_NAME}\" \
    --gcs-bucket \"${GCS_BUCKET}\" \
    --project \"${PROJECT_ID}\" \
    --location \"${LOCATION}\" \
    --service-account \"${SERVICE_ACCOUNT}\""

# Add optional network configuration
if [ -n "${NETWORK:-}" ]; then
    CMD="${CMD} --network \"${NETWORK}\""
fi

if [ -n "${RESERVED_IP_RANGES:-}" ]; then
    CMD="${CMD} --reserved-ip-ranges ${RESERVED_IP_RANGES}"
fi

# Execute the command
eval $CMD

echo "Pipeline submitted successfully!"
echo "You can monitor the pipeline in the Vertex AI console:"
echo "https://console.cloud.google.com/vertex-ai/pipelines?project=${PROJECT_ID}"