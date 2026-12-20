---
id: "moe-architecture-and-conditional-computation"
---

# 학습 계약

## 학습 범위

Expert 선택, routing과 combine, capacity, load balancing, 활성 파라미터와 모델 실행 의미를 다룬다.

## 학습 목표

- Dense FFN과 sparse MoE layer의 차이를 conditional computation 관점에서 설명할 수 있다.
- 총 파라미터 수와 token당 활성 파라미터 수를 구분할 수 있다.
- Router score, top-k gating, weighted combine의 forward path를 설명할 수 있다.
- Expert capacity와 overflow semantics가 모델 동작을 어떻게 바꾸는지 말할 수 있다.
- Load-balancing objective가 필요한 이유와 한계를 설명할 수 있다.
- GShard top-2와 Switch Transformer top-1을 구조적 trade-off로 비교할 수 있다.
- Runtime이 알아야 할 serving contract를 작성할 수 있다.
