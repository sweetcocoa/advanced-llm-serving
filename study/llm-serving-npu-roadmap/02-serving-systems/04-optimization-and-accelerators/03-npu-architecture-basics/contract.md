---
id: "npu-architecture-basics"
---

# 학습 계약

## 학습 범위

On-chip memory, DMA, 연산 특화와 fusion을 통해 NPU의 데이터 이동 및 실행 제약을 설명한다.

## 학습 목표

- SRAM, DMA, fusion을 따로 외우지 않고 `on-chip residency`라는 한 장면으로 묶어 설명한다.
- 장치와 런타임에 관한 근거로 특화 효율과 범용성의 선택 기준을 말할 수 있다.
- GPU와 NPU를 단순 속도 비교가 아니라 execution model 차이로 구분한다.
- 고정 shape와 긴 resident path가 있는 워크로드, 반대로 reshape·cache·host 왕복이 많은 워크로드를 가려낸다.
