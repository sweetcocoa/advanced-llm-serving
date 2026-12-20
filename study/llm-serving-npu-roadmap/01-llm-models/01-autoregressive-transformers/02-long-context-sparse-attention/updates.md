---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## 2026년 12월: 첫 탐색부터 줄이는 방법

**학습자:** 첫 indexer도 전체 후보를 읽지 않게 할 수 있나요?

**교수자:** ZHA는 KV 위에 여러 수준의 key 요약 트리를 만들고, 위에서 아래로 선택 후보를 좁힙니다. LSA는 학습된 latent 공간에서 key를 계층적으로 묶어 쿼리가 전체 key 대신 클러스터를 점수화하게 합니다. ZHA의 subquadratic 주장은 트리 깊이와 선택 폭의 스케일링 조건을 전제로 하며 초장문 속도 예측과 실측을 구분해야 합니다. LSA가 보고한 10M 문맥의 속도 향상 역시 한 attention 층의 결과이지 전체 LLM 지연이 아닙니다. [S7][S8]

고정 길이 그룹의 요약이 핵심 단어 하나를 가릴 수도 있습니다. 12월의 SCALE은 key 분산이 큰 구간은 더 잘게 나누고 균질한 구간은 합칩니다. 같은 그룹 수에서 평균 요약으로 후보를 좁힌 뒤 토큰 수준에서 정확히 재점수화하며, 저자 실험에서는 고정 블록보다 DSA의 top-2048 후보 recall이 0.32~2.37%p 높았습니다. 이 개선은 모든 질의의 정확한 top-k를 보장하지는 않습니다. [S9]

KPool과 나란히 읽을 때는 후보 단위, 탐색 범위, 선택 결과 재사용, 본 어텐션의 저장 표현을 각각 표시해 보세요.

이어 읽기: [Long-Context Serving and KV Memory](../../../02-serving-systems/02-cache-batching-and-generation/06-long-context-serving-and-kv-memory/README.md)에서 indexer, top-k, KV 조회, 본 어텐션을 따로 측정한다.

[어텐션 헤드와 KV 표현](../03-attention-heads-and-kv-representations/README.md)은 MLA가 저장하는 값을, [Linear Attention과 Hybrid 모델](../04-linear-and-hybrid-attention/README.md)은 과거를 상태에 누적하는 방식을 설명한다.

## 기준일 당시 연구 및 구현 확인 항목

- GLM KPool, DeepSeek CSA/HCA, CSA2에서 어떤 단위로 점수를 매기고 어떤 KV를 읽는지 설명한다.
