#!/usr/bin/env bash

set -euo pipefail
[ "${DEBUG:-}" != "true" ] || set -x

if [[ -z "${ROOT_DIR:-}" ]]; then
  ROOT_DIR="$(git rev-parse --show-toplevel)"
fi

: "${JFROG_IO_USERNAME?"Need to set JFROG_IO_USERNAME"}"
: "${JFROG_IO_PASSWORD?"Need to set JFROG_IO_PASSWORD"}"

# User supplied arguments
GCS_BUCKET=${1}
RUN_TYPE=${2}

export PROJECT_ROOT=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )/..
source "${PROJECT_ROOT}/../.ci/lib.sh"

set_notebook_params

build_and_push_components_and_compile_pipeline

# run the pipeline in Vertex AI
python3 ${PROJECT_ROOT}/run/run_pipeline.py \
        --display-name "${MODEL_NAME}" \
        --gcs-bucket "${GCS_BUCKET}" \
        --project "${PROJECT_ID}" \
        --location "europe-west4" \
        --service-account "${SERVICE_ACCOUNT}" \
        --network "projects/${NETWORK_PROJECT_NUMBER}/global/networks/smartcore"
