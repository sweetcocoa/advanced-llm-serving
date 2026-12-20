---
id: "looped-transformers-and-recurrent-depth"
---

# 학습 계약

## 학습 범위

파라미터 깊이와 계산 깊이의 분리, 반복 hidden state, adaptive halting과 안정성을 모델 관점에서 다룬다.

## 학습 목표

- parameter depth와 computational depth를 분리해 설명할 수 있다.
- ACT, Universal Transformer, DEQ, 현대 looped LLM의 계보와 차이를 연결할 수 있다.
- depth recurrence를 Transformer-XL의 segment recurrence 및 token-time recurrence와 구분할 수 있다.
- 2023년 learning-algorithm 연구와 length generalization 연구가 반복 구조에 기대하는 inductive bias를 설명할 수 있다.
- LLM 규모의 recurrent depth 구현에서 파라미터 공유와 상태 갱신 방식을 비교할 수 있다.
- hidden state의 반복 갱신과 사람이 읽을 수 있는 latent CoT를 동일시하지 않을 수 있다.
- adaptive depth에서 halting, routing, elastic budget이 각각 해결하는 문제를 설명할 수 있다.
- 반복 구조의 계산 예산, 일반화, latent representation 관련 연구 주장을 실험 범위 안에서 평가할 수 있다.
- tied-depth parameter visit를 반영한 residual scaling과 일반 dense-depth scaling의 차이를 설명할 수 있다.
- adaptive exit-state selection과 실제 early exit를 구분할 수 있다.
