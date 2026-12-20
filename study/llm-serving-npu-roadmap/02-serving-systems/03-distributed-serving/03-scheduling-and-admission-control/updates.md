---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: engine token budget과 ingress admission의 경계

현재 vLLM Architecture Overview는 `max_num_batched_tokens` 안에서 실행·대기 요청의 미계산 token을 배정하는 단일 scheduler와 FCFS/priority 정책을 설명한다. [S1] KV allocation이 실패하면 실행 중 요청의 state를 preempt해 대기열로 돌리고, 다시 admission될 때 계산 또는 재사용 경로로 복구한다. 이 내부 정책은 서비스 gateway의 quota, backpressure, tenant별 admission을 대신하지 않는다.

예를 들어 두 tenant의 요청 수가 같더라도 한쪽은 32K prompt, 다른 쪽은 200-token prompt라면 admission에 드는 연산과 KV budget은 다르다. 미계산 prompt token, 이미 활성화된 decode token, KV cache usage, request preemptions 및 queue time을 워크로드별로 관측한다. [S3][S4] 스케줄러 `priority`를 사용하더라도 애플리케이션 정책의 aging, retry jitter, deadline은 별도로 설계·검증한다.

분산 제어 계층에서는 Dynamo의 cache-aware routing처럼 worker에 남은 prefix와 projected load를 함께 본다. [S5] 캐시 hit가 높은 worker에 무한정 요청을 보내면 queue tail이 증가한다. 동일 workload에서 tenant별 p95 TTFT/ITL과 SLO goodput을 검증해 routing, admission, engine scheduling의 효과를 구분한다.
