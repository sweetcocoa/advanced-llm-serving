---
id: "serving-stack-overview"
---

# 학습 계약

## 학습 범위

API, 런타임, backend 및 관측 계층의 책임과 스택 선택에 따른 성능·운영 경계를 다룬다.

## 학습 목표

- API layer, runtime, backend optimization, observability를 서로 다른 책임 계층으로 설명할 수 있다.
- 같은 `/v1/chat/completions` 엔드포인트라도 내부 스택 선택에 따라 운영 복잡도가 달라지는 이유를 말할 수 있다.
- TTFT 저하를 만났을 때 API, queue, prefill, backend 순서로 좁혀 가는 진단 흐름을 설명할 수 있다.
- vLLM 계열의 범용 runtime 선택과 TensorRT-LLM 계열의 backend-specific 선택이 각각 어떤 조직에 맞는지 비교할 수 있다.
