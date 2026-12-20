---
id: "npu-friendly-quantization"
---

# 학습 계약

## 학습 범위

양자화 graph 표현, calibration, granularity와 NPU backend에서의 import·실행 가능성을 다룬다.

## 학습 목표

- `QOperator`와 `QDQ`를 단순 표기 차이가 아니라 배포 artifact 형식의 차이로 설명할 수 있다.
- calibration이 정확도 보정 절차이면서 동시에 재현 가능한 scale/zero-point를 고정하는 과정이라는 점을 말할 수 있다.
- per-tensor/per-channel, symmetric/asymmetric를 품질과 import 복잡도 관점에서 비교할 수 있다.
- `양자화 품질`과 `backend deployability`가 서로 다른 평가 축이라는 점을 사례로 설명할 수 있다.
- QNN EP 경로와 OpenVINO NPU 경로에서 무엇을 먼저 확인해야 하는지 디버깅 순서를 정리할 수 있다.
