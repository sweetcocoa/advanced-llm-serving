---
id: "profiling-debugging-and-bottlenecks"
---

# 학습 계약

## 학습 범위

Trace와 logging을 통해 장치 경계, fallback, compile/초기화, steady-state 및 orchestration 병목을 구분한다.

## 학습 목표

- ORT profiling trace에서 `NPU 사용 중`과 `실제 핵심 경로 offload`를 구분할 수 있다.
- logging/tracing을 써서 fallback 이유와 세션 성립 조건을 trace 위에 덧붙여 읽을 수 있다.
- cast, QDQ, transfer가 각각 작은 이벤트여도 boundary cost로 합쳐질 수 있음을 설명할 수 있다.
- OpenVINO benchmark 결과와 request/performance hint 해석을 분리해 layer 병목과 orchestration 병목을 따로 진단할 수 있다.
- 첫 요청 지연과 steady-state 지연을 섞지 않고 해석할 수 있다.
