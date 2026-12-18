---
title: "긴 문맥을 읽는 방식: DSA, Lightning Indexer, KPool"
module: "LLM 모델 이론"
chapter: "긴 문맥을 읽는 방식: DSA, Lightning Indexer, KPool"
format: "dialogue-lecture"
dialogue_tone: "tutoring"
estimated_reading_time: "25-35 min"
prerequisites: ["Transformer와 Autoregressive Language Model"]
visuals:
  formulas: 1
  mermaid: 1
  local_images: 0
updated_at: "2026-12-18"
source_count: 9
---

# 긴 문맥을 읽는 방식: DSA, Lightning Indexer, KPool

## 수업 개요

긴 계약서 마지막에 “앞에서 정한 갱신 조건이 뭐였지?”라는 질문이 붙었다고 하자. 최근 토큰만 보는 창은 읽을 범위를 쉽게 정하지만, 조건이 문서 앞부분에 있으면 그 위치를 현재 층에서 직접 참조할 수 없다. DeepSeek Sparse Attention(DSA)은 쿼리마다 과거 후보를 점수화해 읽을 위치를 고른다. GLM-5.3-Flash의 KPool은 점수를 매길 후보를 토큰 그룹으로 묶고, DeepSeek-V4의 CSA는 본 어텐션이 읽을 KV 항목까지 압축한다. [S1][S2][S3][S4][S5]

## 학습 목표

- causal sliding window와 쿼리별 sparse selection의 참조 범위를 비교한다.
- Lightning Indexer의 점수와 본 어텐션의 가중치를 구분하고, 양쪽의 계산량을 따로 계산한다.
- GLM KPool, DeepSeek CSA/HCA, CSA2에서 어떤 단위로 점수를 매기고 어떤 KV를 읽는지 설명한다.

## 같은 문맥, 세 가지 선택 단위

**학습자:** 마지막 토큰이 오래된 조항을 참조해야 한다면, sliding window를 무조건 넓혀야 하나요?

**교수자:** 고정된 local window에서는 현재 층이 직접 참조할 수 있는 위치가 거리로 정해집니다. Longformer는 local window에 일부 위치의 global attention을 결합하는 사례입니다. DSA는 쿼리 내용에 따라 참조 위치를 바꾸는 접근입니다. [S1][S2]

예를 들어 causal window가 현재 위치를 포함해 4토큰이면 8번째 쿼리는 5~8번을 본다. 4토큰 블록을 연산 단위로 쓰면 1~4번 블록 전체를 건너뛸 수 있다. 7번째 쿼리는 4~7번을 보므로 두 블록에 걸치고, 블록 내부의 1~3번과 8번은 가린다. 토큰별 참조 규칙을 블록에 옮길 때 이 경계 처리가 필요하다.

**교수자:** DeepSeek-V3.2의 Lightning Indexer는 과거 위치마다 별도의 indexer key를 사용합니다. 쿼리 쪽의 여러 indexer head가 낸 점수를 가중합하고, causal 범위 안에서 상위 위치를 고릅니다. 본 어텐션은 그 위치의 MLA KV 항목을 읽어 자기 가중치로 출력을 계산합니다. 아래 식에서 $I_{t,s}$는 후보의 순위를 매기는 점수입니다. [S2]

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j}\,\mathrm{ReLU}\bigl(q^I_{t,j}\cdot k^I_s\bigr)
$$

**학습자:** 본 어텐션이 상위 $k$개만 보면 prefill 전체도 문맥 길이에 선형인가요?

**교수자:** 길이가 $L$인 causal prefill에서 모든 과거 후보를 점수화하는 V3.2 indexer는 $O(L^2)$이고, 본 어텐션이 읽는 쿼리–KV 쌍은 최대 $O(Lk)$입니다. 쿼리 하나를 처리하는 decode에서는 각각 최대 $O(L)$과 $O(k)$입니다. head와 차원을 고정한 비교입니다. 실제 시간에는 top-k 선택, KV 접근, 구현 방식도 들어갑니다. [S2]

### KPool은 무엇을 묶는가

**학습자:** KPool이 네 토큰을 하나로 묶으면 본 어텐션도 그 대표 벡터 하나만 보나요?

**교수자:** GLM-5.3-Flash에서 묶는 것은 **선택용 indexer key**입니다. 공개 설정은 `index_kpool=4`, `index_topk=2048`, `index_kpool_always_select_tail=true`입니다. Transformers 구현은 최대 512개 완료 그룹을 선택해 토큰 위치로 펼칩니다. 현재 쿼리가 볼 수 있는 미완성 그룹의 꼬리 토큰은 예산 밖에서 최대 3개가 추가됩니다. 따라서 실제 선택 수는 최대 2,051개이며, 그룹 안의 토큰마다 본 어텐션에 들어갈 자격을 다시 순위화하지 않습니다. 고정 그룹 크기 4로 후보 수를 줄여도 전체 그룹을 점수화하는 prefill의 점근적 복잡도는 여전히 이차입니다. [S3][S4]

### CSA는 본 어텐션의 입력도 바꾼다

**교수자:** DeepSeek-V4의 CSA에서는 indexer가 압축 항목을 고르고, 본 어텐션이 **압축된 main KV 항목 자체**를 읽습니다. HCA는 더 강하게 압축한 항목 전체를 참조하며 해당 경로에 top-k indexer가 없습니다. 두 방식은 최근 문맥을 위한 sliding-window 경로를 함께 둡니다. [S5]

```mermaid
flowchart LR
    A["과거 문맥"] --> B["V3.2 DSA: 토큰별 indexer 점수"]
    A --> C["GLM KPool: 그룹별 indexer 점수"]
    A --> D["V4 CSA: 압축 항목별 indexer 점수"]
    B --> E["상위 토큰의 KV를 읽음"]
    C --> F["상위 그룹을 토큰 위치로 펼쳐 KV를 읽음"]
    D --> G["상위 압축 항목의 KV를 읽음"]
```

### 16개 토큰으로 손계산하기

아래는 local window와 꼬리 처리를 빼고 전역 선택 경로만 비교하는 학습용 예다. 본 어텐션의 읽기 예산을 4개 **항목**으로 맞추고, CSA는 설명을 위해 압축 항목 1개가 원문 4토큰을 요약한다고 단순화한다. 실제 V4 CSA의 압축 구간에는 겹침이 있으며, 토큰 KV 4개와 압축 KV 4개가 보존하는 정보도 다르다. [S2][S4][S5]

| 방식 | 쿼리 하나가 점수화할 후보 | 본 어텐션의 전역 입력 |
| --- | --- | --- |
| DSA | 토큰 위치 16개 | 고른 토큰의 KV 4개 |
| KPool, 그룹 크기 4 | 그룹 4개 | 고른 그룹 1개를 펼친 토큰 KV 4개 |
| CSA, 예시 압축 비율 4 | 압축 항목 4개 | 예산 안의 압축 KV 4개 |

핵심 단어 하나가 다른 그룹에 흩어져 있으면 DSA는 각각의 토큰을 독립적으로 고를 수 있다. KPool 사례에서는 한 그룹의 순위가 높아지면 그 안의 토큰들이 함께 선택된다. CSA의 과거 정보는 요약 벡터를 통해 전달된다. 어느 방식이 필요한 근거를 더 잘 보존하는지는 문맥과 모델에 따라 직접 평가해야 한다.

## 심화 읽기: CSA2와 계층형 indexer

**학습자:** CSA2에서 앞 층의 KV를 재사용한다면 어텐션 출력도 같은가요?

**교수자:** 아닙니다. Full 층은 main KV와 indexer K를 만들고 새 top-k를 구합니다. Reindex 층은 그 KV와 indexer K를 공유하지만 새로운 indexer Q로 다시 선택합니다. Reuse 층은 직전 Full/Reindex의 선택 결과까지 공유합니다. 세 방식 모두 자신의 main Q와 local SWA KV로 어텐션을 수행합니다. CSA2는 V4 CSA의 겹치는 압축 구간도 없애고 main KV에서 indexer K를 투영합니다. [S6]

디코더에서 첫 Full 층은 전체 causal 후보를 점수화하고, 블록별 최대 점수로 이후 Reindex 층의 후보 집합도 만듭니다. 고정 후보 예산이라면 이후 indexer의 쿼리당 점수화 비용은 문맥 길이와 무관하지만 첫 탐색은 여전히 전체 범위를 읽습니다. 따라서 CSA2의 계층형 선택 자체를 전체 prefill의 선형화로 해석하면 안 됩니다. [S6]

### 2026년 12월: 첫 탐색부터 줄이는 방법

**학습자:** 첫 indexer도 전체 후보를 읽지 않게 할 수 있나요?

**교수자:** ZHA는 KV 위에 여러 수준의 key 요약 트리를 만들고, 위에서 아래로 선택 후보를 좁힙니다. LSA는 학습된 latent 공간에서 key를 계층적으로 묶어 쿼리가 전체 key 대신 클러스터를 점수화하게 합니다. ZHA의 subquadratic 주장은 트리 깊이와 선택 폭의 스케일링 조건을 전제로 하며 초장문 속도 예측과 실측을 구분해야 합니다. LSA가 보고한 10M 문맥의 속도 향상 역시 한 attention 층의 결과이지 전체 LLM 지연이 아닙니다. [S7][S8]

고정 길이 그룹의 요약이 핵심 단어 하나를 가릴 수도 있습니다. 12월의 SCALE은 key 분산이 큰 구간은 더 잘게 나누고 균질한 구간은 합칩니다. 같은 그룹 수에서 평균 요약으로 후보를 좁힌 뒤 토큰 수준에서 정확히 재점수화하며, 저자 실험에서는 고정 블록보다 DSA의 top-2048 후보 recall이 0.32~2.37%p 높았습니다. 이 개선은 모든 질의의 정확한 top-k를 보장하지는 않습니다. [S9]

KPool과 나란히 읽을 때는 후보 단위, 탐색 범위, 선택 결과 재사용, 본 어텐션의 저장 표현을 각각 표시해 보세요.

이어 읽기: [Long-Context Serving and KV Memory](../../../02-serving-systems/02-cache-batching-and-generation/06-long-context-serving-and-kv-memory/README.md)에서 indexer, top-k, KV 조회, 본 어텐션을 따로 측정한다.

[어텐션 헤드와 KV 표현](../03-attention-heads-and-kv-representations/README.md)은 MLA가 저장하는 값을, [Linear Attention과 Hybrid 모델](../04-linear-and-hybrid-attention/README.md)은 과거를 상태에 누적하는 방식을 설명한다.

## 출처

| ID | 출처 | 발행처 | 날짜 | URL | 이 챕터에서 사용한 역할 |
| --- | --- | --- | --- | --- | --- |
| [S1] | Longformer §3 | Beltagy et al. | 2020 | https://arxiv.org/abs/2004.05150 | local window와 global attention 패턴 |
| [S2] | DeepSeek-V3.2 §2.1, §2.3 | DeepSeek-AI | 2025 | https://arxiv.org/html/2512.02556 | DSA의 점수식, MLA 연동, indexer와 core attention의 비용 |
| [S3] | GLM-5.3-Flash config.json | Z.ai | 2026-12-18 확인 | https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json | 공개 체크포인트의 그룹 크기, 선택 예산과 tail 설정 |
| [S4] | GLM-5.3-Flash indexer 구현 | Hugging Face Transformers | 2026-12-18 확인 | https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modeling_glm5_next.py | 그룹 선택 예산, causal 범위, 토큰 위치 복원과 tail 처리 |
| [S5] | DeepSeek-V4 §2.3 | DeepSeek-AI | 2026 | https://arxiv.org/html/2606.19348 | CSA와 HCA의 main KV 압축 및 local window |
| [S6] | DeepSeek-V4.1-Flash §2.3 | DeepSeek-AI | 2026 | https://arxiv.org/html/2609.19969 | 층 간 KV 및 top-k 재사용과 계층형 indexer |
| [S7] | Subquadratic Attention with a Hierarchical Tree-Structured Indexer | Lufkin et al. | 2026-10-30, v2 2026-11-02 | https://arxiv.org/abs/2610.42112v2 | ZHA의 다단계 탐색과 복잡도 조건 |
| [S8] | Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention | Kubicek et al. | 2026-10-30, v2 2026-11-03 | https://arxiv.org/abs/2610.42147v2 | 학습된 latent clustering과 attention 층 단위 평가 |
| [S9] | Not All Tokens Deserve Equal Resolution: Score-Adaptive Indexing for Sparse Attention in Long-Context LLMs | Qi et al. | 2026-12-05 | https://arxiv.org/abs/2612.09048 | SCALE의 가변 그룹과 token-level refinement |
