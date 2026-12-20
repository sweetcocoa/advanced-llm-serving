---
id: "convergence-as-iterative-refinement"
---

# 학습 계약

## 학습 범위

Diffusion의 상태 복원과 반복 깊이의 hidden-state 갱신을 상태 전이, 수렴과 독립 계산 예산이라는 관점에서 비교한다.

## 학습 목표

- Diffusion LLM과 recurrent-depth Transformer를 공통 상태 전이식으로 표현할 수 있다.
- 공통 식의 `상태`, `조건`, `시간`, `종료 조건`이 두 계열에서 어떻게 다른지 설명할 수 있다.
- Diffusion-forcing 계열의 sampler가 recurrent-depth decoding에서 반복 간 의존성을 재배치하는 원리를 설명할 수 있다.
- Diffusion step 내부에 recurrence를 넣는 모델의 반복 축과 실험 범위를 구분할 수 있다.
- denoising step과 recurrent depth를 독립적인 test-time compute 축으로 보고 예산을 배분할 수 있다.
- 수렴 판정, token freeze, mutable state, KV sharing이 기존 AR serving 계약을 어떻게 바꾸는지 설명할 수 있다.
