NEU-DET (Northeastern University Surface Defect Database)
=========================================================

출처
  Kechen Song (송커천), Northeastern University (중국 동북대학교)
  http://faculty.neu.edu.cn/songkc/en/zdylm/263265/

구성
  열연 강판 표면 결함 6클래스 × 300장 = 1,800장, 그레이스케일 200x200.
  crazing / inclusion / patches / pitted_surface / rolled-in_scale / scratches

라이선스 / 이용 조건
  배포처는 별도의 라이선스 문구를 두지 않고, 사용 시 아래 논문 인용을 요청한다
  ("We would appreciate it if you cite our works when using the database").
  본 저장소는 학술·연구 목적의 비상업적 사용으로 한정해 재배포하며,
  상업적 이용을 원하면 원 배포처의 허락을 받아야 한다.

  - K. Song and Y. Yan, "A noise robust method based on completed local binary
    patterns for hot-rolled steel strip surface defects,"
    Applied Surface Science, vol. 285, pp. 858-864, Nov. 2013.
  - Y. He, K. Song, Q. Meng, Y. Yan, "An End-to-end Steel Surface Defect Detection
    Approach via Fusing Multiple Hierarchical Features,"
    IEEE TIM, 69(4), pp. 1493-1504, 2020.
  - Y. Bao, K. Song, J. Liu, Y. Wang, Y. Yan, H. Yu, X. Li, "Triplet-Graph Reasoning
    Network for Few-shot Metal Generic Surface Defect Segmentation," IEEE TIM, 2021.

저장소 포함 범위
  Docker 데모 재현을 위해 train/validation 서브셋(1,800장)을 저장소에 포함한다.
  Dockerfile 이 data/ 를 이미지에 굽기 때문에, 데이터가 없으면 데모 이미지 빌드가
  깨진다.

디렉토리 구조
  data/NEU-DET/train/images/       (*.jpg)
  data/NEU-DET/train/annotations/  (*.xml)

  shared/paths.py 가 이 경로를 자동 탐색한다.
  (프로젝트 2 실행 시 data/seg_dataset/ 이 자동 생성된다 — gitignore 대상)
  (프로젝트 3에서 MVTec 을 쓰려면 data/mvtec/<category>/ 에 배치)
