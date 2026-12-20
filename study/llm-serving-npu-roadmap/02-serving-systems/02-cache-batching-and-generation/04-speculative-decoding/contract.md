---
id: "speculative-decoding"
---

# 학습 계약

## 학습 범위

Draft 제안과 target 검증, 승인·거절 및 비용 모델을 통해 decode 가속 조건과 실패 원인을 다룬다.

## 학습 목표

- speculative decoding이 `draft 제안 -> target 검증 -> 승인/rollback` 흐름으로 decode latency를 줄이는 원리를 설명할 수 있다.
- 승인율, draft 비용, rollback 길이가 속도 이득을 어떻게 바꾸는지 수식으로 설명할 수 있다.
- free-form 생성, structured output, tool calling처럼 출력 제약이 다른 경로에서 speculative decoding의 우선순위를 구분할 수 있다.
- 속도 향상이 안 나올 때 `decode 병목 여부 -> 승인율 -> draft 비용 -> 스케줄링` 순서로 점검할 수 있다.
