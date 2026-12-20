---
id: "gpu-vs-npu-mental-model"
---

# 학습 계약

## 학습 범위

GPU와 NPU의 실행 계약, shape 및 partition 안정성, escape 경로와 전력·지연 비용을 다룬다.

## 학습 목표

- GPU와 NPU를 연산 장치 이름이 아니라 서로 다른 실행 계약으로 설명할 수 있다.
- 공식 문서가 직접 말하는 runtime 사실과 설계 해석을 구분할 수 있다.
- `stable block`, `variable decode`, `unsupported-op escape path`를 기준으로 partition을 고를 수 있다.
- sustained decode 길이, thermal budget, battery target, compile amortization, handoff 횟수, escape 확률을 함께 적어 `유연성`과 `전력 효율`을 동시에 평가할 수 있다.
- hybrid 구성이 빨라 보이는데도 실제 latency와 총 시스템 전력이 함께 나빠지는 경계를 설명할 수 있다.
