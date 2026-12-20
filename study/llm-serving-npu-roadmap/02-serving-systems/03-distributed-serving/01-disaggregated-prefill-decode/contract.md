---
id: "disaggregated-prefill-decode"
---

# 학습 계약

## 학습 범위

Prefill과 decode 자원 분리, KV 전송과 대기열 비용 및 적합한 workload를 다룬다.

## 학습 목표

- prefill과 decode가 왜 서로 다른 병목을 만드는지 설명할 수 있다.
- disaggregated prefill/decode의 이득 조건을 `대기열 절감`과 `KV 이동 비용`의 균형으로 설명할 수 있다.
- 긴 입력 요약, 멀티테넌트 챗봇, 구조화된 짧은 응답 같은 workload에서 분리 설계의 우선순위를 구분할 수 있다.
- 성능 문제가 생겼을 때 `TTFT`, `토큰당 지연`, `KV 전송`, `스케줄링` 순서로 진단할 수 있다.
