FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    RVC_ROOT=/opt/RVC \
    WORKSPACE_DIR=/workspace \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3-pip \
    ffmpeg \
    git \
    wget \
    curl \
    build-essential \
    libsndfile1 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git /opt/RVC

RUN pip install --no-cache-dir \
    torch==2.3.1 \
    torchaudio==2.3.1 \
    numpy==1.26.4 \
    faiss-cpu \
    praat-parselmouth \
    pyworld \
    ffmpeg-python \
    av \
    librosa \
    soundfile \
    scipy \
    torchcrepe \
    "mcp[cli]>=1.6.0,<2.0.0"

RUN mkdir -p /opt/RVC/assets/hubert /opt/RVC/assets/rmvpe /opt/RVC/assets/pretrained_v2 \
    && wget -q -O /opt/RVC/assets/hubert/hubert_base.pt https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt \
    && wget -q -O /opt/RVC/assets/rmvpe/rmvpe.pt https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt \
    && wget -q -O /opt/RVC/assets/pretrained_v2/f0G48k.pth https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/pretrained_v2/f0G48k.pth \
    && wget -q -O /opt/RVC/assets/pretrained_v2/f0D48k.pth https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/pretrained_v2/f0D48k.pth

WORKDIR /app
COPY . /app
RUN ln -sf /opt/RVC/assets /app/assets && mkdir -p /workspace

EXPOSE 8080

CMD ["python3", "src/rvc_mcp/server.py"]
