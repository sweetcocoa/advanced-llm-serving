---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: client/server 지연과 SLO goodput 대조

- vLLM benchmark CLI의 TTFT는 client가 첫 token/chunk를 받을 때까지의 요청 경과 시간이며, TPOT는 첫 token 이후 시간을 나머지 출력 token 수로 나눈다. ITL은 streaming 도착 간격을 표본으로 삼으므로 한 stream chunk에 여러 token이 포함되면 token별 실제 생성 시간과 다를 수 있다. output이 1 token인 요청의 TPOT는 따로 처리한다. [S1]
- server의 request queue/prefill/decode 시간과 prefill KV computed tokens를 함께 모으면 client 지연과 서버 내부 병목을 더 잘 구별할 수 있다. prefill/decode 분리에서 KV connector/transfer가 추가되므로 phase별 latency와 cache 및 전송 상태를 같이 수집한다. [S3][S2]
- [실습] prompt/output 길이 및 동시성, arrival rate, prefix hit 조건으로 부하를 나누어 throughput, p50/p95/p99 TTFT와 TPOT, 오류율, SLO goodput(설정한 SLO를 충족한 성공 요청/초)을 보고한다. routing 비교에서는 cache locality와 worker load를 함께 기록한다. 서빙 엔진의 generation success와 업무 schema-valid/usable success도 별개 분모로 보고한다. [S1][S4]
