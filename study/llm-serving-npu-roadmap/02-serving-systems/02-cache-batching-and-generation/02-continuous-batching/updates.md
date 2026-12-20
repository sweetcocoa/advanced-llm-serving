---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 7. 2026년의 엔진은 static batch보다 token-level scheduler에 더 가깝다

**학습자:** 그래서 최신 서빙 엔진이 token-level scheduler에 가깝다는 말이 나오는군요.

**교수자:** 그렇습니다. vLLM은 block 기반 KV 관리와 continuous batching을 함께 설명하는 대표 사례이고 [S1][S2], TensorRT-LLM은 prefix reuse와 disaggregated serving을 별도 기능으로 문서화합니다 [S3][S4]. 공통된 메시지는 하나입니다. 현대 엔진은 "한 번 batch를 짜서 끝내는 장치"가 아니라, 토큰 생성 중에도 admission과 cache lifecycle을 계속 조정하는 실행기라는 것입니다.

## 2026-12-20 검토: 요청 개수 대신 step의 토큰과 KV 예산

vLLM V1 scheduler는 현재 실행 중인 요청과 대기 요청을 하나의 token budget으로 관리한다. Chunked prefill은 남은 budget에 들어가는 prompt 일부를 decode 요청과 함께 실행한다. [S2][S5]

가상의 step에서 `max_num_batched_tokens=2048`, 단일 토큰씩 생성하는 decode 64개, 미처리 prompt 8192 tokens라고 하면, 다른 제약이 없는 경우 prefill은 최대 1984 tokens부터 처리할 수 있다. 이는 예약 예시이고 실제 엔진의 step 길이는 KV block 가용량, prefix hit, speculative 경로, chunk 정렬에 따라 달라진다.

KV가 부족해지면 vLLM은 실행 요청을 preempt하고 재스케줄할 수 있다. V1의 기본 경로는 기존 계산을 다시 수행하는 방식이며 prefix reuse 또는 connector가 일부 비용을 회복할 수 있다. [S2] 관측할 지표는 iteration token 수, request queue, preemptions, 실제 uncached prefill tokens다. [S6] 단일 batch-size 숫자로 처리량을 설명하기보다 stream tail과 수용량을 함께 기록한다.
