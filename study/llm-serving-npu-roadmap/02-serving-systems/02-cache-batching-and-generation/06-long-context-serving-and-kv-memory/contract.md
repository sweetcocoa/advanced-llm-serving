---
id: "long-context-serving-and-kv-memory"
---

# 학습 계약

## 학습 범위

긴 문맥의 prefill 계산, KV 상주·재사용·전송·offload 비용과 운영 전략을 다룬다.

## 학습 목표

- 긴 context 문제를 `prefill 병목`과 `KV 이동/상주 병목`으로 나눠 설명할 수 있다.
- block 단위 KV 재사용과 common prefix block 개념이 왜 긴 입력에서 특히 가치가 커지는지 설명할 수 있다.
- host offload, context parallel, disaggregated serving이 각각 어떤 병목에 먼저 대응하는지 구분할 수 있다.
- 긴 문서 QA, 긴 대화 세션, prefix가 거의 겹치지 않는 요약 서비스의 디버깅 순서를 다르게 잡을 수 있다.
