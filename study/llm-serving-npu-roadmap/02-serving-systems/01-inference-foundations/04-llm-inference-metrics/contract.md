---
id: "llm-inference-metrics"
---

# 학습 계약

## 학습 범위

TTFT, TPOT, 요청·토큰 처리량, utilization 등 inference 지표의 정의와 단계별 진단을 다룬다.

## 학습 목표

- `TTFT`를 `queue`, `prefill`, `schedule`, `first decode`로 나눠 설명할 수 있다.
- `TPOT`이 첫 토큰 이후의 decode 리듬을 나타낸다는 점을 설명할 수 있다.
- `throughput`을 `request throughput`과 `output-token throughput`으로 나눠 정의하고 각각의 쓰임을 말할 수 있다.
- `utilization`이 중요한 운영 지표이지만 목표 함수 그 자체는 아니라는 점을 설명할 수 있다.
- 출처 기반 사실과 교수자의 운영 해석을 구분해 사례별 우선 지표를 정할 수 있다.
