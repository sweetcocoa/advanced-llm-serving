---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## Part 11. SCSE와 2026년 8월의 상태 동역학

**교수자:** looped Transformer의 공유 block은 반복마다 다른 hidden-state 분포를 만납니다. additive input injection 구조에서는 원 입력에서 만든 신호를 매 step 다시 넣기도 합니다. 이때 기준 상태에서조차 shared transition이 계속 상태를 밀어내면, 반복 외삽이 불안정해질 수 있습니다.

SCSE(Source-Centered State Evolution)는 learned anchor $a(x)$와 그 anchor로부터의 deviation $\delta^{(r)}$를 나눕니다.

$$
h^{(r)}=a(x)+\delta^{(r)}, \qquad
\delta^{(r+1)}=U_\theta(\delta^{(r)},a(x),r)
$$

설계상 zero deviation을 zero로 보내 anchor가 one-step fixed point가 되게 하면서, nonzero deviation에는 state-dependent update를 허용합니다. 저자들은 WikiText-2/103, web-corpus pretraining과 transfer, LAMBADA에서 통제된 recurrent quality frontier 개선을 보고했습니다 [S14]. 이는 모든 looped LLM이 고정점으로 수렴해야 한다는 주장이 아니라, input conditioning과 reference-preserving recurrence를 양립시키는 한 architecture 제안입니다.

**학습자:** DEQ와 다시 가까워진 것처럼 보입니다.

**교수자:** 좋은 관찰입니다. 둘 다 상태 전이를 dynamical system과 fixed point 언어로 읽습니다. 하지만 DEQ는 equilibrium solve 자체가 모델 계산의 중심이고 [S4], SCSE는 유한한 recurrent trajectory가 anchor에서 불필요하게 밀려나지 않도록 전이 구조를 제약합니다 [S14]. 같은 수학 언어를 공유한다고 같은 모델은 아닙니다.

#### 시각 자료 3. 2016-2026 계보
```mermaid
flowchart LR
    A["2016 ACT"] --> U["2018 Universal Transformer"]
    U --> D["2019 DEQ adjacent branch"]
    U --> L["2023 learning algorithms"]
    L --> G["2024 length generalization"]
    G --> H["2025 Huginn"]
    H --> C["2025 latent-CoT caveat"]
    H --> M["2025 Mixture-of-Recursions"]
    H --> O["2025 Ouro"]
    O --> F["2026 LoopFormer"]
    H --> T["2026 Loop Think Generalize"]
    H --> Q["2026 LOTUS"]
    H --> P["2026 DeepLoop scaling"]
    H --> B["2026 Looped Mamba / Hybrid"]
    U --> S["2026 SCSE"]
```

## Part 12. 2026년 11~12월: 어떤 표현을 다음 반복에 넘길까

**학습자:** 같은 block을 반복하더라도 이전 loop의 출력을 그대로 넘길 필요는 없겠네요?

**교수자:** 그렇습니다. ARLoop는 residual stream에 모든 층의 출력을 단순 누적하는 대신, 이전 깊이의 표현에 attention을 적용해 필요한 표현을 다시 읽습니다. 깊이 방향 sliding window도 실험했고, 1.2B 모델을 0.5T token과 3회 recurrence로 사전학습한 결과를 보고했습니다. 이 window는 sequence 위치가 아니라 **이전 layer/loop 출력의 범위**입니다. 해당 연구의 benchmark 결과를 모든 규모의 looped 모델에 일반화하지는 않습니다. [S17]

12월 11일 개정된 Rectified Looped Transformer(RLT)는 반대로 현재 state와 block의 prediction을 반복별 보간 비율로 섞는 feedback을 설계합니다. 추가 학습 파라미터 없이 state norm과 perturbation의 증폭을 제어하려는 방법입니다. 이론적 bound에는 가정이 있으며, 더 매끄러운 trajectory가 항상 정답에 도달한다는 보장은 없습니다. [S18]

**학습자:** 이전 토큰의 모든 loop별 KV를 저장하면 이점이 사라질 수 있는데요.

**교수자:** Looped CED는 global KV를 생성하는 causal encoder의 공유 block을 반복하고, decoder는 그 KV를 읽는 비대칭 구조를 사용합니다. 학습 중 각 round가 같은 깊이의 과거 KV를 보되, 확률적으로 반복 횟수를 바꿔 후기 state의 안정화를 유도합니다. 추론에서는 과거 토큰의 마지막 round KV만 남기는 실험에서 작은 모델의 언어 모델링 품질을 유지했습니다. 일반적인 fixed-depth checkpoint에 마지막 KV를 그대로 공유해도 된다는 결론은 아닙니다. 552B DeepSeek 기반의 서빙 실험은 loop 학습을 하지 않은 원 가중치 또는 dummy weight로 비용을 측정한 것이므로, 그 규모에서도 품질을 잃지 않는다는 실증은 아닙니다. [S19]

**학습자:** 2026년 12월 18일 기준으로 이 계보의 가장 방어적인 결론은 무엇입니까?

**교수자:** 네 문장으로 정리할 수 있습니다.

첫째, recurrent depth는 파라미터를 추가하지 않고 유효 계산 깊이를 늘리는 독립적인 scaling axis입니다. 둘째, iterative algorithm과 compositional task에서는 반복 구조가 유용한 inductive bias가 될 수 있지만 자연어 추론 전체로 자동 일반화되지는 않습니다. 셋째, latent computation은 관찰되지만 해석 가능한 latent CoT는 supervision과 probe에 따라 별도로 입증해야 합니다. 넷째, adaptive depth가 실제 효율이 되려면 모델의 halting 신호뿐 아니라 ragged batching, KV semantics, kernel utilization을 처리하는 runtime이 필요합니다.

## 기준일 당시 연구 및 구현 확인 항목

- Huginn과 Ouro가 LLM 규모에서 recurrent depth를 구현한 방식을 비교할 수 있다.
- LoopFormer, `Loop, Think, & Generalize`, LOTUS, SCSE의 주장을 실험 범위 안에서 평가할 수 있다.
