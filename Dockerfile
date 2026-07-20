# 산업 결함 검사 데모 이미지 (CPU 전용 — GPU 없이 어디서나 실행 가능)
#   docker run --rm -v "$PWD/output:/app/output" ghcr.io/cmk77/defect-inspection:latest
FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/cmk77/defect-inspection" \
      org.opencontainers.image.description="NEU-DET 강판 결함 검사 파이프라인 데모 (OpenCV 전처리 → U-Net → PatchCore)"

ENV PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU 전용 PyTorch (CUDA 빌드 대비 이미지 크기 대폭 절감)
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# PatchCore 백본(ResNet18 ImageNet 가중치)을 빌드 시점에 캐시 → 실행 시 네트워크 불필요
RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)"

# 코드 + 데이터(NEU-DET) + 학습된 가중치(best.pt, bank.pt)를 모두 내장
COPY shared/ shared/
COPY data/ data/
COPY project1-preprocess/ project1-preprocess/
COPY project2-segmentation/ project2-segmentation/
COPY project3-anomaly/ project3-anomaly/
COPY demo.sh .

CMD ["bash", "demo.sh"]
