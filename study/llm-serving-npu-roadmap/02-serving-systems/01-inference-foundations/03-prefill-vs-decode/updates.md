---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: chunked prefill이 만드는 혼합 step

V1 scheduler에는 prefill과 decode 전용의 별도 전역 실행 루프가 필수적이지 않다. 각 요청의 계산된 token 수와 step 예산으로 일을 배정하며, chunked prefill에서는 진행 중인 decode를 우선하고 남은 `max_num_batched_tokens`를 prefill chunk에 사용할 수 있다. [S2][S5]

예를 들어 512-token step budget에 decode 요청 24개가 각각 새 토큰 하나를 계산하면 남은 예산은 단순화한 가정에서 488개다. 새로운 2048-token prompt는 여러 step에 나뉠 수 있다. 실제 예산에는 speculative token, padding, scheduler 제약 등이 추가될 수 있다. 작은 chunk는 스트리밍 지연을 보호하지만 prompt 완료를 더 늦출 수 있으므로 p95 TTFT와 ITL을 함께 비교한다. [S5]

분리형 prefill은 이 간섭을 별도 worker pool로 분리하는 방법이다. transfer 및 queueing 비용이 생기고 throughput 개선이 보장되지 않는다. vLLM은 현재 해당 기능을 experimental로 문서화하고 있어 connector와 모델별 지원 조건을 확인해야 한다. [S6][S4]
