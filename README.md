# advanced-llm-serving

`LLM Knowledge Atlas`는 모델 이론, 서빙 시스템, 종합 설계를 마인드맵과 선수 지식 테크트리로 탐색하는 정적 학습 사이트다.

## 구조
- `curriculum/`: 학습 설계 계약, 작성·출처·시각 자료 규칙 및 챕터 규격
- `study/llm-serving-npu-roadmap/`: 챕터별 학습 계약과 가변 학습 콘텐츠
- `site/static`: GitHub Pages용 정적 자산
- `scripts/build_github_pages.py`: `study`를 읽어 `docs/` 사이트를 생성하는 빌드 스크립트
- `scripts/knowledge_map.py`: 챕터의 선수 지식과 분류 관계를 그래프 데이터로 생성하고 검증
- `scripts/chapter_history.py`: Git의 챕터 원본 편집 기록을 읽어 페이지에 반영
- `study/llm-serving-npu-roadmap/related-chapters.json`: 서로 다른 챕터를 연결하는 개념·구현 관계
- `study/llm-serving-npu-roadmap/concept-terms.json`: 개념 연결어 및 지도용 표시 이름
- `docs`: GitHub Pages 배포 산출물

## 로컬 빌드
```bash
python3 scripts/build_github_pages.py
```

빌드가 끝나면 `docs/index.html`이 생성된다.

지도와 검색을 포함하여 로컬에서 확인하려면 `python3 -m http.server 8000 --directory docs`를 실행하고 [localhost:8000](http://localhost:8000/)을 연다.

그래프의 분류는 폴더 계층에서, 선수 학습은 `README.md`의 `prerequisites`와 `contract.md`의 명시적인 챕터 ID에서 생성된다. 영역 간의 개념 연결은 `related-chapters.json`에 ID와 연결 이유로 기록한다.

## 학습 콘텐츠 개정

[학습 설계 계약](curriculum/curriculum.md), [작성 원칙](curriculum/authoring-guide.md), [챕터 템플릿](curriculum/chapter-template.md), [출처 정책](curriculum/source-policy.md)을 따른다.

| 챕터 파일 | 개정 목적 |
| --- | --- |
| `contract.md` | 챕터 ID, 학습 범위, 학습 완료 기준. 커리큘럼 설계 변경 시 개정 |
| `README.md` | 학습 본문, 읽기 시간, 선수 지식 관계 |
| `updates.md` | 기술·연구 업데이트 및 내용 검토 기준일 `reviewed_at` |
| `quiz.md`, `assets/` | 학습 평가, 시각 자료, 이미지 출처 |

웹의 내용 기준일은 `updates.md`의 `reviewed_at`에서, 최종 편집 및 편집 이력은 Git에 커밋된 챕터 원본 기록에서 가져온다. 사이트 배포용 GitHub Actions는 전체 Git 이력을 체크아웃하며, 로컬 빌드의 이력도 현재 체크아웃에서 확인 가능한 커밋을 기준으로 한다.

## GitHub Pages 배포
1. 저장소를 GitHub에 푸시한다.
2. GitHub 저장소 설정에서 `Pages`를 연다.
3. Source를 `GitHub Actions`로 선택한다.
4. `main`에 푸시하면 `.github/workflows/deploy-pages.yml`이 `docs/`를 다시 빌드하고 배포한다.

브랜치 기반 배포를 선호하면 `Deploy from a branch` + `main` / `/docs`로 바꿔도 동작한다.
