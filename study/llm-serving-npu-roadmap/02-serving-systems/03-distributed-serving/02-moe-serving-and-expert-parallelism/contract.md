---
id: "moe-serving-and-expert-parallelism"
---

# 학습 계약

## 학습 범위

MoE의 dispatch·expert·combine 실행과 expert 배치, all-to-all 통신, 불균형 및 tail latency를 다룬다.

## 학습 목표

- Dispatch-all-to-all-expert-combine 실행 경로를 설명할 수 있다.
- Expert Parallelism(EP)과 dense Tensor Parallelism(TP)을 구분할 수 있다.
- Hot expert와 straggler가 step tail latency를 만드는 과정을 설명할 수 있다.
- Expert placement와 EPLB의 효과와 비용을 말할 수 있다.
- Low-batch workload에서 amortization이 깨지는 조건을 판단할 수 있다.
- Router, queue, fabric, placement 순서로 장애를 진단할 수 있다.
