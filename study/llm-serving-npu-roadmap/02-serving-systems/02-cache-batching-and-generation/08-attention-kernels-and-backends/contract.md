---
id: "attention-kernels-and-backends"
---

# 학습 계약

## 학습 범위

Softmax attention의 memory IO 최적화와 kernel, API, serving backend의 책임 및 정확도·성능 비교 조건을 다룬다.

## 학습 목표

- 타일링과 online softmax가 점수 행렬의 메모리 IO를 줄이는 원리를 설명할 수 있다.
- Attention API, kernel과 serving backend의 역할 및 선택 제약을 비교할 수 있다.
- 동일 입력과 조건에서 backend의 정확도, latency, 메모리를 검증할 수 있다.
