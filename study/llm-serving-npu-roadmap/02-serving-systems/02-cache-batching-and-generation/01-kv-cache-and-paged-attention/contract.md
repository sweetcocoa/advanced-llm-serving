---
id: "kv-cache-and-paged-attention"
---

# 학습 계약

## 학습 범위

KV cache 재사용, 논리·물리 메모리 용량, fragmentation과 PagedAttention의 block 관리 원리를 다룬다.

## 학습 목표

- KV cache가 decode 계산량을 줄이는 핵심 상태라는 점을 설명할 수 있다.
- KV cache가 커질수록 왜 memory footprint가 곧 운영 제약이 되는지 설명할 수 있다.
- 연속 메모리 할당 방식이 가변 길이 요청에서 왜 fragmentation을 키우는지 말할 수 있다.
- PagedAttention이 block table로 무엇을 바꾸는지 설명할 수 있다.
- prefix reuse와 cache placement를 같은 문제로 보면 안 되는 이유를 구분할 수 있다.
