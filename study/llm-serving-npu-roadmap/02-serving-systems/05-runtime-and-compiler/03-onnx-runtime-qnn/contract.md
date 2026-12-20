---
id: "onnx-runtime-qnn"
---

# 학습 계약

## 학습 범위

ONNX Runtime QNN EP의 graph partition, context 준비, 실제 장치 실행과 fallback 진단을 다룬다.

## 학습 목표

- QNN EP가 ONNX Runtime session 안에서 graph를 QNN subgraph와 비QNN 구간으로 나누는 구조를 설명한다.
- Snapdragon PC에서 subgraph fragmentation이 왜 latency를 망칠 수 있는지 진단 순서로 설명한다.
- init/context 준비 비용과 steady-state 실행 시간을 분리해 읽는다.
- QNN-friendly 모델 수정이 portability와 충돌하는 지점을 비교 스택과 함께 설명한다.
