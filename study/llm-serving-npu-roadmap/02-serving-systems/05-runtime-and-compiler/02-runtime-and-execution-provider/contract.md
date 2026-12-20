---
id: "runtime-and-execution-provider"
---

# 학습 계약

## 학습 범위

런타임·Execution Provider의 세션 준비, 장치 선택, 지원 조건, compile/import·artifact 재사용의 책임을 다룬다.

## 학습 목표

- 세션 생성 시 runtime이 확인하는 항목을 `model graph`, `shape/quantization 조건`, `device target`, `artifact hit 여부`로 정리할 수 있다.
- QNN EP에서 provider/session option이 왜 admission 조건과 artifact reuse 경로를 함께 드러내는지 설명할 수 있다.
- 배포 전 precompile과 앱 내 compile/import 경로에서 재사용할 artifact의 차이를 비교할 수 있다.
- OpenVINO NPU에서 device/property surface와 `ov::cache_dir`가 compile/import 분기를 어떻게 드러내는지 설명할 수 있다.
- 첫 실행만 느린 앱이나 장치별 warm start 차이를 보면 먼저 어떤 runtime surface를 확인해야 하는지 판단할 수 있다.
