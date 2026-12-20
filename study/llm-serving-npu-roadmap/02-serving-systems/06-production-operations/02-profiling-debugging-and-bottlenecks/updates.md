---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: provider trace와 device별 실측 지표

- ORT의 session profiling은 JSON trace에서 operator 실행과 timing을 읽게 해 준다. Windows ETW 및 runtime logging으로 provider 등록·allocation·partition 관련 사건을 대조한다. trace 수집 overhead가 있으므로 계측을 끈 실측 baseline도 유지한다. [S1][S2]
- 현재 QNN plugin EP는 버전·backend에 맞춰 profiling_level과 profiling output을 설정한다. QNN/QAIRT가 생성한 profile, ORT partition/CPU fallback, host↔device transfer를 같은 요청 구간으로 정렬한다. 기존 내장형 EP의 옵션 예제는 legacy 기준이다. [S6][S7]
- OpenVINO benchmark_app은 latency/throughput hint, -pc 및 -exec_graph_path 등을 통해 layer별 counter와 실행 graph를 보고할 수 있다. [실습] compile/first inference와 warm steady-state를 구별하고 모델·input shape·nireq·hint를 같은 조건에 맞춘 뒤 병목을 판단한다. [S4][S5]
