---
id: "iterative-generation-serving"
---

# 학습 계약

## 학습 범위

Diffusion과 recurrent-depth 생성의 비표준 상태, cache 가능 경계, 반복 scheduling 및 운영 지원을 검증하는 방법을 다룬다.

## 학습 목표

- 반복 생성 모델의 native engine 통합, 부분 실행 지원, 연구용 구현을 구분할 수 있다.
- 엔진의 모델 및 요청 상태 인터페이스가 비표준 생성 상태를 담는 방식을 설명할 수 있다.
- 공통 runtime contract와 모델별 통합·평가의 책임을 구분할 수 있다.
- 서빙 엔진의 text dLLM 지원 범위와 성숙도를 공식 자료에 근거해 비교할 수 있다.
- 반복 생성 cache 최적화가 재사용하는 상태와 근사하는 연산을 구분할 수 있다.
- Diffusion inference framework의 구성 요소와 특정 serving 엔진 통합을 구분할 수 있다.
- 반복 prefill/decode와 계산·token budget 기반 scheduling을 설명할 수 있다.
- Rollback을 보존하기 위한 prompt와 response cache 경계를 설명할 수 있다.
- Token 단위 continuous batching과 반복 깊이 단위 continuous batching의 차이를 설명할 수 있다.
- 공개 코드의 존재, release status, benchmark 조건, 운영 기능을 따로 확인해 도입 결정을 내릴 수 있다.
