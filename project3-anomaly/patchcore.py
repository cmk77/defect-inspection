"""
patchcore.py
============
PatchCore 이상탐지 직접 구현 (라이브러리 의존 최소화).

핵심 아이디어 (정상 데이터만 학습):
  1) 사전학습 CNN(ResNet)의 중간층 특징을 패치 단위로 추출
  2) 정상 이미지들의 패치 특징을 메모리뱅크에 저장
     (+ greedy coreset subsampling 으로 대표 패치만 남겨 경량화)
  3) 테스트 이미지 각 패치의 '가장 가까운 정상 패치까지 거리' = 이상 점수
  4) 패치 점수를 이미지 크기로 복원 → 픽셀 이상맵 + 이미지 이상점수

결함 샘플이 거의 없는 산업 현장의 현실적 SOTA 접근.
참고: Roth et al., "Towards Total Recall in Industrial Anomaly Detection"(2022).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# ---------------------------------------------------------------------------
# 특징 추출기: ResNet 중간층 (layer2 + layer3) 결합
# ---------------------------------------------------------------------------

class FeatureExtractor(nn.Module):
    """ImageNet 사전학습 ResNet18의 layer2/layer3 특징을 추출.
    두 층을 같은 해상도로 맞춰 concat → 지역+의미 정보 결합.
    """

    def __init__(self):
        super().__init__()
        try:
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            net = torchvision.models.resnet18(weights=weights)
        except Exception:
            net = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        # x: (B,3,H,W) 정규화된 입력
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)   # stride 8
        f3 = self.layer3(f2)  # stride 16
        # f3 를 f2 해상도로 업샘플 후 concat
        f3u = F.interpolate(f3, size=f2.shape[-2:],
                            mode="bilinear", align_corners=False)
        feat = torch.cat([f2, f3u], dim=1)  # (B, C2+C3, h, w)
        return feat


# ---------------------------------------------------------------------------
# Coreset subsampling (greedy k-center)
# ---------------------------------------------------------------------------

def greedy_coreset(features, n_select=2000, device="cpu", seed=0,
                   dist_chunk=4096):
    """패치 특징에서 대표 부분집합 선택 (greedy k-center).

    대규모(수십만 패치)에서도 동작하도록 GPU 배치 거리계산 사용.
    features: (N, D) tensor (CPU). 반환: 선택된 인덱스 리스트.

    n_select : 뽑을 패치 수 (비율이 아니라 절대 개수 — 메모리 예측 가능).
    dist_chunk : argmax 갱신 시 한 번에 처리할 후보 패치 수.
    """
    n = features.shape[0]
    n_select = min(max(1, n_select), n)
    rng = np.random.default_rng(seed)

    feats = features.to(device)
    # 사전 계산: 각 패치의 제곱노름 (거리계산 가속용)
    feat_sq = (feats ** 2).sum(dim=1)               # (N,)
    min_dist = torch.full((n,), float("inf"), device=device)

    selected = []
    cur = int(rng.integers(n))
    for _ in range(n_select):
        selected.append(cur)
        # cur 와 전체의 L2 거리^2 = |x|^2 + |c|^2 - 2 x·c  (전체 GPU 한 번에)
        c = feats[cur]                              # (D,)
        dots = feats @ c                            # (N,)  행렬-벡터곱(빠름)
        d2 = feat_sq + feat_sq[cur] - 2 * dots      # (N,)  거리 제곱
        min_dist = torch.minimum(min_dist, d2)
        min_dist[cur] = -1                          # 재선택 방지
        cur = int(torch.argmax(min_dist).item())
    return selected


# ---------------------------------------------------------------------------
# PatchCore 본체
# ---------------------------------------------------------------------------

class PatchCore:
    def __init__(self, device="cpu", coreset_size=2000, n_neighbors=1,
                 max_patches=120000):
        self.device = device
        self.extractor = FeatureExtractor().to(device)
        self.coreset_size = coreset_size      # 최종 메모리뱅크 패치 수
        self.max_patches = max_patches        # coreset 입력 상한(랜덤 서브샘플)
        self.n_neighbors = n_neighbors
        self.memory_bank = None      # (M, D)
        self.feat_hw = None          # 특징맵 해상도 (h, w)

        # ImageNet 정규화 (1채널을 3채널로 복제해 사용)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _prep(self, batch):
        """(B,1,H,W) [0,1] → (B,3,H,W) 정규화."""
        if batch.shape[1] == 1:
            batch = batch.repeat(1, 3, 1, 1)
        batch = (batch - self.mean.to(batch.device)) / self.std.to(batch.device)
        return batch

    def _patch_features(self, batch):
        """배치 → 패치 특징 (B*h*w, D), 그리고 (h,w) 반환."""
        x = self._prep(batch).to(self.device)
        feat = self.extractor(x)                 # (B,D,h,w)
        b, d, h, w = feat.shape
        self.feat_hw = (h, w)
        feat = feat.permute(0, 2, 3, 1).reshape(-1, d)  # (B*h*w, D)
        return feat

    def fit(self, normal_loader):
        """정상 이미지들로 메모리뱅크 구축.

        대규모 대응:
          1) 전체 패치 특징 수집
          2) max_patches 초과 시 랜덤 서브샘플 (메모리/시간 상한)
          3) greedy coreset 으로 coreset_size 개 대표 패치 선택
        """
        all_feats = []
        for batch in normal_loader:
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            f = self._patch_features(batch).cpu()
            all_feats.append(f)
        feats = torch.cat(all_feats, dim=0)      # (N, D)
        n_total = feats.shape[0]
        print(f"  수집된 패치: {n_total:,} (dim={feats.shape[1]})")

        # 1) 너무 많으면 랜덤 서브샘플
        if n_total > self.max_patches:
            rng = np.random.default_rng(0)
            sel = rng.choice(n_total, self.max_patches, replace=False)
            feats = feats[sel]
            print(f"  랜덤 서브샘플 → {self.max_patches:,} 패치")

        # 2) greedy coreset (GPU 배치)
        idx = greedy_coreset(feats, n_select=self.coreset_size,
                             device=self.device)
        self.memory_bank = feats[idx].to(self.device)
        print(f"  coreset 선택 → {len(idx):,} 패치 (메모리뱅크)")
        return self

    @torch.no_grad()
    def predict(self, batch):
        """배치 이상탐지.
        반환: image_scores (B,), anomaly_maps (B,1,H,W) — 입력 해상도로 복원.
        """
        H, W = batch.shape[-2:]
        x = self._prep(batch).to(self.device)
        feat = self.extractor(x)                 # (B,D,h,w)
        b, d, h, w = feat.shape
        patches = feat.permute(0, 2, 3, 1).reshape(-1, d)  # (B*h*w, D)

        # 각 패치 → 메모리뱅크 최근접 거리
        dists = torch.cdist(patches, self.memory_bank)     # (B*h*w, M)
        knn, _ = torch.topk(dists, k=self.n_neighbors,
                            dim=1, largest=False)
        patch_scores = knn.mean(dim=1)           # (B*h*w,)

        score_maps = patch_scores.reshape(b, 1, h, w)
        anomaly_maps = F.interpolate(score_maps, size=(H, W),
                                     mode="bilinear", align_corners=False)
        # 이미지 점수 = 맵의 최댓값
        image_scores = anomaly_maps.amax(dim=(1, 2, 3))
        return image_scores.cpu(), anomaly_maps.cpu()


if __name__ == "__main__":
    # 구조 검증
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pc = PatchCore(device=device, coreset_size=500, max_patches=20000)
    normal = [torch.rand(4, 1, 192, 192) for _ in range(3)]  # 12장 정상
    pc.fit(normal)
    print(f"memory bank: {tuple(pc.memory_bank.shape)}  "
          f"feat_hw={pc.feat_hw}")
    test = torch.rand(2, 1, 192, 192)
    s, m = pc.predict(test)
    print(f"image_scores={s.numpy().round(3)}  maps={tuple(m.shape)}")
