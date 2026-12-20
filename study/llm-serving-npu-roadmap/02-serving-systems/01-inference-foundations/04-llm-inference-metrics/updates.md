---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: TPOT·ITL과 측정 위치를 구분한다

현재 vLLM benchmark CLI에서 client TTFT는 요청 전송부터 첫 streamed output까지다. ITL은 연속 streamed output 사이 간격을 모은 값이고, TPOT은 요청별로 $(T_{end}-T_{first})/(N_{out}-1)$을 계산한 뒤 집계한다. 여러 토큰이 한 stream chunk로 전송되는 speculative decoding에서는 둘을 같은 지표로 비교하면 안 된다. [S5]

예를 들어 100 ms에 첫 출력이 오고, 140 ms에 세 토큰, 180 ms에 마지막 한 토큰이 도착하면 ITL 샘플은 40 ms, 40 ms이고 TPOT은 20 ms/token이다(총 5 토큰). 출력이 하나뿐이면 분모가 0이므로 TPOT을 별도 처리한다. 단일 요청의 학습용 사례다.

Production Metrics에는 `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, `vllm:time_to_first_token_seconds`가 정의돼 있다. [S3] 최신 CLI는 `--enable-per-request-metrics`를 켠 서버에서 queue time과 server TTFT를 별도로 보존할 수 있다. 이 모드에는 계측 오버헤드가 있어 성능 표와 진단 실행을 구분한다. [S5]
