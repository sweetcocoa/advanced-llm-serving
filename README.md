# advanced-llm-serving

`LLM Knowledge Atlas`는 모델 이론, 서빙 시스템, 종합 설계를 마인드맵과 선수 지식 테크트리로 탐색하는 정적 학습 사이트다.

## 구조
- `study/llm-serving-npu-roadmap`: 원본 학습 콘텐츠 소스
- `site/static`: GitHub Pages용 정적 자산
- `scripts/build_github_pages.py`: `study`를 읽어 `docs/` 사이트를 생성하는 빌드 스크립트
- `scripts/knowledge_map.py`: 챕터의 선수 지식과 분류 관계를 그래프 데이터로 생성하고 검증
- `study/llm-serving-npu-roadmap/related-chapters.json`: 서로 다른 챕터를 연결하는 개념·구현 관계
- `docs`: GitHub Pages 배포 산출물

## 로컬 빌드
```bash
python3 scripts/build_github_pages.py
```

빌드가 끝나면 `docs/index.html`이 생성된다.

지도와 검색을 포함하여 로컬에서 확인하려면 `python3 -m http.server 8000 --directory docs`를 실행하고 [localhost:8000](http://localhost:8000/)을 연다.

그래프의 분류는 폴더 계층에서, 선수 학습은 각 챕터의 `prerequisites`에서 생성된다. 다른 영역과의 개념 연결은 `related-chapters.json`에 챕터의 안정적인 ID와 연결 이유로 기록한다.

## GitHub Pages 배포
1. 저장소를 GitHub에 푸시한다.
2. GitHub 저장소 설정에서 `Pages`를 연다.
3. Source를 `GitHub Actions`로 선택한다.
4. `main`에 푸시하면 `.github/workflows/deploy-pages.yml`이 `docs/`를 다시 빌드하고 배포한다.

브랜치 기반 배포를 선호하면 `Deploy from a branch` + `main` / `/docs`로 바꿔도 동작한다.
