# ============================
# SAREE VTON HYBRID DOCKERFILE
# ============================

FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

# ----------------------------
# Basic Setup
# ----------------------------
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-dev \
    git wget curl unzip nano \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ----------------------------
# Working Directory
# ----------------------------
WORKDIR /app

# ----------------------------
# Copy Repository
# ----------------------------
COPY . /app

# ----------------------------
# Install Requirements
# ----------------------------
RUN pip3 install --upgrade pip
RUN pip3 install -r requirements.txt

# ----------------------------
# Expose Ports
# ----------------------------
EXPOSE 8000    # FastAPI
EXPOSE 7860    # Gradio

# ----------------------------
# Startup Options
# ----------------------------
# CHOOSE ONE AT RUNTIME:
#   docker run ... saree-vton python fastapi_app.py
#   docker run ... saree-vton python gradio_app.py
#   docker run ... saree-vton python infer.py ...

CMD [ "python3", "fastapi_app.py" ]
