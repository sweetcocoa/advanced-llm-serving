---
id: "transformer-and-autoregressive-lm"
---

# 학습 계약

## 학습 범위

Transformer decoder의 구조, causal probability factorization, 학습과 autoregressive 생성의 차이, 런타임이 보존할 모델 의미를 다룬다.

## 학습 목표

- Transformer decoder block에서 self-attention, MLP, residual connection, normalization의 역할을 구분할 수 있다.
- causal mask가 미래 token의 정보 누출을 막으면서 모든 학습 위치의 loss를 동시에 계산하게 하는 원리를 설명할 수 있다.
- sequence probability와 next-token conditional probability의 관계를 식으로 설명할 수 있다.
- 같은 모델도 training에서는 여러 위치를 병렬 계산하지만 generation에서는 출력 의존성 때문에 순차적으로 진행되는 이유를 말할 수 있다.
- hidden width, layer depth, attention head, MLP가 표현과 capacity에 기여하는 방식을 과장 없이 설명할 수 있다.
- tokenizer, position, attention semantics, logits 등 serving system이 보존해야 할 model contract를 작성할 수 있다.
