# ------------------------------------------------------------------------------
# Base image
# ------------------------------------------------------------------------------
# CUDA-enabled Python image with CUDA user-space libraries (libcudart, cuDNN, NCCL, etc.).
# You can replace this with your preferred CUDA-enabled Python base image
ARG BASE_IMAGE=nvidia/cuda:12.4-devel-ubuntu22.04
FROM ${BASE_IMAGE} AS build

# Install Python 3.12 if not present in base image
RUN apt-get update && apt-get install -y python3.12 python3.12-pip python3.12-venv && \
    ln -sf /usr/bin/python3.12 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.12 /usr/bin/python
WORKDIR /opt/app

# Install gcc as bitsandbytes requires a C compiler for JIT compilation of quantised compute kernels
RUN apt-get update -y \
    && apt-get install gcc -y \
    && rm -rf /var/lib/apt/lists/*

# Set the CC env var
ENV CC=/usr/bin/gcc

# ------------------------------------------------------------------------------
# Python dependencies
# ------------------------------------------------------------------------------

# Copy local PyTorch CUDA wheel and requirements file into the image.
COPY torch-2.6.0+cu124-cp312-cp312-linux_x86_64.whl .
COPY requirements.txt .

# Install PyTorch CUDA wheel explicitly (without deps to prevent pip from fetching CPU builds).
# Ensure that 'torch', 'torchvision', or 'torchaudio' are NOT listed in requirements.txt.
# Note: You may need to download the appropriate PyTorch wheel for your CUDA version

RUN python -m pip install --no-cache-dir --no-deps ./torch-2.6.0+cu124-cp312-cp312-linux_x86_64.whl

# Install remaining Python dependencies.
RUN python -m pip install --no-cache-dir -r requirements.txt
    
# ------------------------------------------------------------------------------
# Application code
# ------------------------------------------------------------------------------

COPY ./src /opt/app/
COPY ../../data /opt/app/data

# ------------------------------------------------------------------------------
# Environment configuration
# ------------------------------------------------------------------------------

# Extend Python path to include app directory (preserve existing PYTHONPATH if present)
ENV PYTHONPATH=/opt/app${PYTHONPATH:+:$PYTHONPATH}
# Configure Hugging Face timeouts (adjust as needed for your environment)
ENV HF_HUB_ETAG_TIMEOUT=86400
ENV HF_HUB_DOWNLOAD_TIMEOUT=86400
# ENV HF_ENDPOINT=your-hf-mirror-endpoint  # Uncomment and set if using HF mirror
# Ensure CUDA libraries are visible at runtime (preserve existing LD_LIBRARY_PATH if present)
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/local/nvidia/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
