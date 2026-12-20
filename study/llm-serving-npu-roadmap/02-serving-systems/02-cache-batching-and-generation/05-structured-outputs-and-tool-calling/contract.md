---
id: "structured-outputs-and-tool-calling"
---

# 학습 계약

## 학습 범위

구조화 출력의 제약 생성·검증과 도구 호출의 세션 상태·오케스트레이션 비용을 다룬다.

## 학습 목표

- structured output을 후처리 파싱이 아니라 constrained decoding으로 설명할 수 있다.
- tool calling latency를 단일 decode 시간이 아니라 세션 오케스트레이션 비용으로 분해할 수 있다.
- KV cache reuse, disaggregated prefill/decode, speculative decoding이 structured output과 tool calling workload에 어떤 식으로 엮이는지 비교할 수 있다.
- strict schema, 느슨한 schema, post-hoc validation, tool calling 분할 설계 중 무엇을 선택할지 기준을 세울 수 있다.
