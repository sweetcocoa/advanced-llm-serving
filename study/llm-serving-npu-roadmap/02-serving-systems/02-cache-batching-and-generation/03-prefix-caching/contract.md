---
id: "prefix-caching"
---

# 학습 계약

## 학습 범위

공통 prefix의 계산 재사용, hit·invalidation·cache placement와 적합한 workload를 다룬다.

## 학습 목표

- prefix caching이 어떤 종류의 요청에서 효과가 큰지 설명할 수 있다.
- prefix caching과 KV cache reuse를 운영 관점에서 구분할 수 있다.
- hit율, invalidation 비용, prefill/decode 분리 여부를 함께 보고 진단 순서를 세울 수 있다.
