---
id: "continuous-batching"
---

# 학습 계약

## 학습 범위

Step 수준의 가변 요청 편입과 완료 처리, token budget, scheduler가 처리량과 지연에 미치는 영향을 다룬다.

## 학습 목표

- continuous batching이 static batching보다 throughput과 latency를 함께 개선할 수 있는 이유를 설명할 수 있다.
- decode step마다 비는 slot을 바로 채우는 것이 왜 장비 효율과 연결되는지 수식으로 해석할 수 있다.
- prefill-heavy 요청과 decode-heavy 요청이 섞일 때 scheduler가 무엇을 우선순위로 다뤄야 하는지 말할 수 있다.
- continuous batching, PagedAttention, prefix reuse, disaggregated serving의 관계를 운영 관점에서 구분할 수 있다.
