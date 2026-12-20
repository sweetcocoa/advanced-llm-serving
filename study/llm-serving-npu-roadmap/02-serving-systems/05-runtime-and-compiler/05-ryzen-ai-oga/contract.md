---
id: "ryzen-ai-oga"
---

# 학습 계약

## 학습 범위

Ryzen AI의 OGA 실행에서 NPU-only와 hybrid의 phase 배치, artifact·버전 호환성과 시스템 비용을 다룬다.

## 학습 목표

- Ryzen AI hybrid에서 각 장치가 맡는 생성 phase와 runtime·artifact 버전에 따른 실행 조건을 확인할 수 있다.
- hybrid와 NPU-only가 서로 다른 artifact·실행 계약임을 설명할 수 있다.
- TTFT, TPS, 에너지, handoff 비용을 같은 실험에서 비교할 수 있다.
- Ryzen AI, OGA, 모델 artifact의 버전 조합을 배포 계약으로 관리할 수 있다.
