# Z-Vision

Z-Image-Turbo 기반 AI 이미지 생성 웹 애플리케이션

## 지원 백엔드

| 백엔드 | 플랫폼 | 속도 | 설명 |
|--------|--------|------|------|
| **MLX** | Apple Silicon (M1/M2/M3/M4) | 빠름 | 4스텝 ~20초 |
| **CUDA** | NVIDIA GPU | 가장 빠름 | RTX 3090 기준 ~5초 |
| **MPS** | Apple Metal | 보통 | PyTorch Metal 백엔드 |
| **CPU** | 모든 플랫폼 | 느림 | 폴백 옵션 |

## 요구사항

- Python 3.10+
- 최소 16GB RAM (Apple Silicon) 또는 8GB VRAM (CUDA)
- MLX 백엔드는 **mflux 0.18 이상** (그 이전 버전은 Z-Image 임포트 경로가 다릅니다)
- PyTorch 백엔드는 **diffusers 0.36 이상** (`ZImagePipeline`이 처음 들어온 버전)

> Base 모델은 비증류 원본이라 Turbo보다 메모리를 더 씁니다.

## 설치

### Apple Silicon (M1/M2/M3/M4) - 권장

```bash
cd z-vision
python -m venv venv
source venv/bin/activate

# 공통 패키지 + MLX
pip install pillow gradio huggingface-hub
pip install mflux
```

### NVIDIA GPU (CUDA)

```bash
cd z-vision
python -m venv venv
source venv/bin/activate

# 전체 패키지 설치
pip install -r requirements.txt
```

### CPU / Intel Mac

```bash
pip install -r requirements.txt
```

## 실행

```bash
python app.py
```

브라우저에서 http://localhost:7860 접속

## 모델 선택

UI 상단에서 두 가지 중 고를 수 있습니다.

| | Turbo | Base |
|---|---|---|
| 성격 | 증류(distilled) — 소스텝 고속 | 비증류 원본 — 디테일 풍부 |
| 스텝 | 2~10 | 2~50 (30~50 권장) |
| CFG(guidance) | 사용 안 함 (0.0 고정) | 동작 (기본 4.0) |
| 네거티브 프롬프트 | **반영 안 됨** | 반영됨 |

Turbo는 guidance가 0으로 고정되는 증류 모델이라 네거티브 프롬프트가 동작하지 않습니다. 그래서 Turbo 선택 시 해당 입력란은 비활성화됩니다.

모델을 바꾸면 로드된 모델이 폐기되고 새로 로딩됩니다.

## 기능

### 이미지 생성 (Text-to-Image)

- 텍스트 프롬프트로 이미지 생성
- 한국어/영어 프롬프트 지원
- 자동 백엔드 감지 (MLX → CUDA → MPS → CPU)
- 백엔드별 최적화된 기본 설정
- 이미지 크기 조절 (512px ~ 백엔드별 최대값, 64px 단위)
- 시드 값으로 재현 가능한 결과 (`-1` = 랜덤)
- **네거티브 프롬프트** — 제외할 요소 지정 (Base 모델 전용)
- 자동 이미지 저장 (`outputs/` 폴더)
- 예제 프롬프트 5종 제공

### 이미지 변형 (Image-to-Image)

- 입력 이미지 + 프롬프트로 변형 생성
- **변형 강도(Strength)** 조절: `0.1` (원본 유지) ~ `1.0` (완전 변형), 기본값 `0.6`
- **네거티브 프롬프트** 지원 (Base 모델 전용)
- **모든 백엔드에서 동작** — MLX 포함 (mflux 0.18부터 지원)

### LoRA

- `loras/` 폴더의 `.safetensors` 파일을 자동 스캔
- UI에서 최대 **3개까지 동시 적용**, 슬롯별 강도(0~2) 개별 조절
- MLX·Diffusers 백엔드 모두 지원

### 업스케일

- **Real-ESRGAN 4x** 업스케일 (예: 1024 → 4096)
- T2I / I2I 양쪽에서 체크박스로 사용
- 최초 사용 시 모델을 자동 다운로드하는 지연 로딩 방식

### 사용성

- **Progress Bar**: 생성 진행률 + **ETA(예상 남은 시간)** 실시간 표시
- **취소 기능**: 생성 중 취소 버튼으로 중단
- **버튼 토글**: 상태에 따라 생성 ↔ 취소 버튼 자동 전환
- **모델 언로드**: 🗑️ 버튼으로 메모리 즉시 해제 (GPU 캐시 포함)
- **OOM 안내**: 메모리 부족 시 백엔드별 해결 방법 안내 메시지 표시

진행률과 취소는 **MLX 백엔드에서도 동작합니다.** mflux 0.18이 스텝 콜백을 제공하면서 지원됐습니다.

## 백엔드별 권장 설정

아래는 **Turbo 모델 기준**입니다. Base 모델은 백엔드와 무관하게 30~50 스텝을 권장합니다.

| 백엔드 | 스텝 수 | 기본 이미지 크기 | 최대 크기 |
|--------|---------|------------------|-----------|
| MLX | 4 | 512x512 | 1536 |
| CUDA | 6-8 | 1024x1024 | 2048 |
| MPS | 6 | 512x512 | 1024 |
| CPU | 4 | 512x512 | 768 |

## LoRA 사용법

1. `loras/` 폴더에 `.safetensors` 파일을 넣습니다. (폴더는 실행 시 자동 생성)
2. 앱을 실행하면 UI의 **🎨 LoRA 설정** 항목에서 파일 목록이 자동으로 나타납니다.
3. 슬롯 1~3에서 원하는 LoRA를 선택하고 강도를 조절합니다. (선택 안 함 = `없음`)

```
z-vision/
└── loras/
    ├── zy_CinematicShot_zit.safetensors
    └── anime_style.safetensors
```

## 모델 정보

| 용도 | 모델 |
|------|------|
| 이미지 생성 (Turbo) | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) — S3-DiT (6B), 증류 모델, 소스텝 고속 생성 |
| 이미지 생성 (Base) | [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) — S3-DiT (6B), 비증류 원본, CFG 동작 |
| 업스케일 | [ai-forever/Real-ESRGAN](https://huggingface.co/ai-forever/Real-ESRGAN) — `RealESRGAN_x4.pth` (spandrel 로더) |

## 파일 구조

```
z-vision/
├── app.py              # 메인 앱 (통합 버전)
├── loras/              # LoRA 파일 (.safetensors)
├── outputs/            # 생성된 이미지
└── requirements.txt
```
