---
id: "onnx-graph-and-lowering"
---

# 학습 계약

## 학습 범위

모델 중간 표현, graph partition, layout 변환, lowering 및 fallback을 배포 실행 경로로 연결한다.

## 학습 목표

- ONNX를 배포 완료 지점이 아니라 `중간 표현`으로 설명할 수 있다.
- graph partition, layout 변환, lowering, unsupported op fallback이 하나의 실행 흐름에서 어떻게 이어지는지 말할 수 있다.
- ONNX Runtime QNN Execution Provider 경로와 MLIR/IREE 경로가 각각 어디에 초점을 두는지 비교할 수 있다.
- 표준 인터페이스를 유지할 때 얻는 이점과 backend 특화 최적화를 밀어 넣을 때 생기는 비용을 선택 기준으로 정리할 수 있다.
