---
id: "openvino-npu"
---

# 학습 계약

## 학습 범위

OpenVINO NPU device 선택, 일반 graph와 GenAI pipeline의 실행 제약, compile/cache 및 대안 경로를 다룬다.

## 학습 목표

- `compile_model(..., "NPU")`, `AUTO`, `HETERO`의 차이를 설명할 수 있다.
- 일반 OpenVINO graph 경로의 shape 제약과 GenAI NPU LLM pipeline의 dynamic prompt mode를 구분할 수 있다.
- 첫 실행 지연을 steady-state 성능과 분리해 FEIL/FIL, model caching 관점으로 해석할 수 있다.
- supported data types와 feature support 제한이 왜 CPU/GPU 대안을 다시 열어 두게 만드는지 설명할 수 있다.
- OpenVINO NPU, Intel NPU Acceleration Library, Windows ML이 서로 다른 제어면이라는 점을 구분할 수 있다.
