---
id: "vllm-tensorrt-llm-neuron-comparison"
---

# 학습 계약

## 학습 범위

범용 serving runtime, NVIDIA 특화 최적화, Neuron의 accelerator 실행 경계와 모델 온보딩·버전·운영 선택을 비교한다.

## 학습 목표

- 세 runtime을 모델 온보딩, 최적화 깊이, 하드웨어 종속성, 버전 계약으로 비교할 수 있다.
- TensorRT-LLM의 disaggregated serving이 만드는 이득과 handoff 비용을 함께 설명할 수 있다.
- Neuron의 serving engine 통합 경로와 legacy 배포 경로를 구분할 수 있다.
- Neuron에서 SDK, plugin, vLLM, hardware generation, compiled artifact를 함께 고정해야 하는 이유를 설명할 수 있다.
