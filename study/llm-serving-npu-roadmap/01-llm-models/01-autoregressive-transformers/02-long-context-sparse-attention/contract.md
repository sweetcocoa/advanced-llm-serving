---
id: "long-context-sparse-attention"
---

# 학습 계약

## 학습 범위

긴 문맥에서 token, block, 압축 표현 단위로 참조 범위를 선택하는 sparse attention 모델과 선택·본 attention의 비용을 다룬다.

## 학습 목표

- causal sliding window와 쿼리별 sparse selection의 참조 범위를 비교한다.
- Lightning Indexer의 점수와 본 어텐션의 가중치를 구분하고, 양쪽의 계산량을 따로 계산한다.
- Token·block·압축 표현 기반 선택 방식에서 점수 계산 단위와 실제 읽는 KV 표현의 차이를 설명한다.
