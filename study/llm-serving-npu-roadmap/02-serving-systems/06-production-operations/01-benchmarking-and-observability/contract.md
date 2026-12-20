---
id: "benchmarking-and-observability"
---

# 학습 계약

## 학습 범위

재현 가능한 benchmark, workload별 지표, 운영 관측과 phase별 병목 가설을 연결한다.

## 학습 목표

- benchmark scorecard와 observability dashboard가 서로 다른 질문에 답한다는 점을 설명할 수 있다.
- 단일 평균 latency가 workload mix 변화를 가릴 수 있다는 점을 설명할 수 있다.
- `TTFT`를 queue, prefill, first-token 단계로 분해해 병목 가설을 세울 수 있다.
- TensorRT-LLM의 disaggregated serving 관점을 prefill/decode 분리 계측의 직접 근거와 연결할 수 있다.
- structured output 서비스에서 `schema-valid rate` 같은 보조 지표를 별도로 두는 이유를 교수자 운영 휴리스틱 수준에서 설명할 수 있다.
