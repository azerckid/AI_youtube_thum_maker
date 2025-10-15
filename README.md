# YouTube Thumbnail Maker

YouTube 썸네일 생성 프로젝트

## 빠른 시작

### 1. 의존성 설치
```bash
uv sync
```

### 2-1. Jupyter Notebook으로 작업
```bash
uv run jupyter notebook
# 또는
uv run jupyter lab
```

### 2-2. Python 스크립트로 작업
```bash
uv run python your_script.py
```

## 필수 요구사항

- [uv](https://docs.astral.sh/uv/) 설치 필요
  ```bash
  # macOS/Linux
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

## 주요 라이브러리

- Jupyter Notebook
- Pillow (이미지 처리)
- OpenCV (고급 이미지 처리)
- NumPy, Pandas, Matplotlib

## 유용한 명령어

```bash
# 패키지 추가
uv add <패키지명>

# Python 인터프리터 실행 (가상환경 내)
uv run python

# 가상환경 활성화 (수동)
source .venv/bin/activate  # macOS/Linux
```

