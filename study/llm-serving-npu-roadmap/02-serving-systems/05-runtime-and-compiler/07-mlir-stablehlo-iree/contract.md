---
id: "mlir-stablehlo-iree"
---

# 학습 계약

## 학습 범위

중간 표현, dialect legality, decomposition/lowering, dispatch와 compiler·runtime artifact 경로를 다룬다.

## 학습 목표

- ONNX, StableHLO, MLIR, IREE가 서로 다른 층위의 답을 준다는 점을 설명할 수 있다.
- `ONNX import 성공`과 `lowering 준비 완료`가 다른 상태라는 점을 `R_lowering`으로 설명할 수 있다.
- 더 이른 decomposition이 왜 dispatch 수 증가로 이어질 수 있는지 `G_net` 관점으로 말할 수 있다.
- IREE를 볼 때 compiler만이 아니라 runtime artifact path까지 같이 봐야 하는 이유를 설명할 수 있다.
- 디버깅 순서를 `입력 의미 -> dialect legality -> dispatch/artifact -> backend 세부 조정`으로 정리할 수 있다.
