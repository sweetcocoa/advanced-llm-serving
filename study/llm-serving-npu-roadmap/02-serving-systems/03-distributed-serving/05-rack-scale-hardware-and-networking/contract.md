---
id: "rack-scale-hardware-and-networking"
---

# 학습 계약

## 학습 범위

장치 간 fabric, scale-out network, KV transfer, topology-aware 배치와 전력·냉각 제약을 다룬다.

## 학습 목표

- scale-up fabric, scale-out network, KV transfer가 LLM serving SLO에 어떻게 연결되는지 설명할 수 있다.
- prefill/decode disaggregation이 왜 네트워크와 memory ownership 문제를 만든다는 점을 말할 수 있다.
- rack-scale 시스템에서 GPU 개수보다 topology-aware placement가 중요한 이유를 설명할 수 있다.
- power, cooling, HBM capacity, RDMA 같은 하드웨어 조건을 `운영 지표`로 바꿔 읽을 수 있다.
