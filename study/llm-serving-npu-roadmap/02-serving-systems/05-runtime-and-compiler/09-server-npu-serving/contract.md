---
id: "server-npu-serving"
---

# 학습 계약

## 학습 범위

서버 NPU의 cluster 자원 배치, compiled graph, collective, 버전 및 운영 성숙도 판단을 다룬다.

## 학습 목표

- on-device NPU offload와 server NPU serving의 운영 경계를 구분할 수 있다.
- Neuron과 Ascend에서 collective가 TP/EP와 tail latency에 미치는 영향을 설명할 수 있다.
- compiled graph의 이득과 shape/topology/version 제약을 함께 설명할 수 있다.
- Attention-FFN 분리와 장치 간 connector, graph 실행 범위의 지원과 실험 성숙도를 구분할 수 있다.
- runtime stack 전체를 하나의 version matrix로 고정하는 배포 계약을 만들 수 있다.
