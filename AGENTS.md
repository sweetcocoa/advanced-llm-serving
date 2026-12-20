# Knowledge Atlas 작업 지침

학습 콘텐츠 집필·최신화 작업에서는 `curriculum/curriculum.md`, `curriculum/authoring-guide.md`, `curriculum/chapter-template.md`, `curriculum/source-policy.md`와 대상 챕터의 `contract.md`를 먼저 읽는다.

일반적인 콘텐츠 수정은 `README.md`, `updates.md`, `quiz.md`, `assets/`, 가변 지식 관계 데이터에 반영한다. 학습 계약의 개정은 커리큘럼 변경 작업으로 수행한다. `reviewed_at`은 내용을 실제 재검토한 날짜로 기록한다.

공통 UI와 사이트 빌드는 `site/static/` 및 `scripts/`에서 수정한다. `docs/`는 `python3 scripts/build_github_pages.py`로 재생성한다. `python3 -m unittest discover -s tests -v`로 검증한다.
