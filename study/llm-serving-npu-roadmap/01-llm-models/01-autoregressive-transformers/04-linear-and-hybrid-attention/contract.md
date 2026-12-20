---
id: "linear-and-hybrid-attention"
---

# 학습 계약

## 학습 범위

토큰별 KV 저장과 recurrent state 갱신의 차이, 선형·선택적 상태 갱신 및 softmax attention을 섞는 모델의 실행 의미를 다룬다.

## 학습 목표

- Softmax attention의 토큰별 KV 저장과 선형 attention의 반복 상태 갱신을 비교할 수 있다.
- 선택적 state update가 참조 범위와 상태 크기에 미치는 영향을 설명할 수 있다.
- Hybrid layer 구성에서 state와 KV를 런타임이 각각 관리하는 이유를 설명할 수 있다.
