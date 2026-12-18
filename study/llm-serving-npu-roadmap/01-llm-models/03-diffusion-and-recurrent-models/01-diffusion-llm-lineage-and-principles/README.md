---
title: "Diffusion LLM의 계보와 생성 원리"
module: "LLM 모델 이론"
chapter: "Diffusion LLM의 계보와 생성 원리"
format: "dialogue-lecture"
dialogue_tone: "tutoring"
estimated_reading_time: "60-80 min"
prerequisites: ["Transformer와 Autoregressive Language Model"]
visuals:
  formulas: 4
  mermaid: 3
  external_images: 1
updated_at: "2026-12-18"
source_count: 25
---

# Diffusion LLM의 계보와 생성 원리

## 수업 개요
Diffusion LLM은 GPT의 decode loop를 조금 빠르게 만든 기법이 아니라, sequence의 확률 분해와 생성 순서를 다시 설계한 LLM 계보다. autoregressive LM이 왼쪽 prefix에서 다음 token 하나를 샘플링하는 반면, diffusion LM은 오염되거나 masking된 sequence를 여러 단계에 걸쳐 복원한다. 한 단계에서 여러 위치를 함께 예측할 수 있고, infilling이나 arbitrary-order generation이 자연스럽지만, 여러 번의 full/block pass와 token dependency 문제가 새로운 비용으로 생긴다 [S3][S6][S9].

이 챕터는 이미지 diffusion의 비유에서 멈추지 않는다. 연속 embedding diffusion, categorical/discrete diffusion, absorbing-mask diffusion, score-based diffusion, block diffusion을 구분하고, LLaDA와 Dream 이후 대규모 diffusion LLM이 무엇을 바꿨는지 살펴본다. 특히 2025년 후반부터 뚜렷해진 AR-to-block-diffusion 전환 계보를 독립된 흐름으로 다룬다. 마지막에는 2026년 8월 최신 연구가 드러낸 commitment order와 pretraining-generation mismatch까지 연결한다 [S15][S16][S18][S19][S20][S21].

## 학습 목표
- AR factorization과 diffusion reverse process를 수식과 실행 순서로 비교할 수 있다.
- continuous text diffusion과 discrete/masked diffusion의 차이를 설명할 수 있다.
- D3PM, Diffusion-LM, SEDD, MDLM, LLaDA, Dream, Block Diffusion의 기여를 시간순으로 연결할 수 있다.
- from-scratch dLLM과 AR-to-block-diffusion conversion의 학습·추론 계약을 비교할 수 있다.
- parallel decoding이 실제 latency 개선을 보장하지 않는 이유를 설명할 수 있다.
- arbitrary-order generation, rollback, infilling의 장점과 token dependency 위험을 함께 설명할 수 있다.
- 2026년 최신 논문을 모델 규모, objective, sampler, serving interface 문제로 나눠 읽을 수 있다.

## 수업 전에 생각할 질문
- `[MASK]`를 맞히는 BERT와 masked diffusion LM은 어디서 갈라지는가?
- 한 번에 네 token을 확정하면 왜 항상 네 배 빨라지지 않는가?
- 왼쪽부터 쓰지 않아도 된다는 자유가 수학 문제에서는 왜 실패 원인이 될 수 있는가?

## 강의 스크립트

### Part 1. AR과 diffusion은 무엇을 factorize하는가
**교수자:** autoregressive LM의 생성 계약은 분명합니다. 길이 $n$인 응답의 확률을 왼쪽에서 오른쪽으로 분해합니다.

$$
p_\theta(x_{1:n}\mid c)=\prod_{i=1}^{n}p_\theta(x_i\mid c,x_{<i})
$$

이 식은 causal KV cache, token-level continuous batching, streaming API와 잘 맞습니다. 반면 뒤의 token은 앞 token이 정해져야 샘플링할 수 있습니다 [S1].

**학습자:** diffusion LM은 sequence 전체 확률을 직접 한 번에 내놓습니까?

**교수자:** 한 번에 끝내지는 않습니다. 먼저 clean sequence $x^{(0)}$를 점차 오염시키는 forward process $q$를 정합니다. inference에서는 단순한 prior $x^{(T)}$에서 시작해 학습한 reverse process를 반복합니다.

$$
q(x^{(1:T)}\mid x^{(0)})=\prod_{t=1}^{T}q(x^{(t)}\mid x^{(t-1)}),
\qquad
p_\theta(x^{(0:T)})=p(x^{(T)})\prod_{t=T}^{1}p_\theta(x^{(t-1)}\mid x^{(t)},t,c)
$$

이미지에서는 Gaussian noise가 자연스럽지만 token은 categorical value입니다. 그래서 텍스트 diffusion의 초기 역사는 `어떤 상태 공간에서 무엇을 noise로 볼 것인가`의 역사입니다 [S2][S3][S4].

#### 시각 자료 1. 두 생성 계약
```mermaid
flowchart LR
    subgraph AR["Autoregressive"]
        A0["prompt"] --> A1["token 1"] --> A2["token 2"] --> A3["token 3"]
    end
    subgraph DL["Masked diffusion"]
        D3["MASK MASK MASK"] --> D2["MASK token MASK"] --> D1["token token MASK"] --> D0["완성 sequence"]
    end
```

### Part 2. 연속 embedding과 이산 token, 두 갈래의 출발
**학습자:** token에 중간값이 없다면 diffusion을 어떻게 적용했습니까?

**교수자:** 첫 번째 길은 token을 embedding으로 바꾼 뒤 연속 벡터에 Gaussian noise를 더하는 것입니다. Diffusion-LM은 word-vector sequence를 denoise하고, 중간 latent에 gradient guidance를 적용해 syntax나 semantic attribute를 제어했습니다 [S4]. 장점은 연속 diffusion 도구를 활용할 수 있다는 점이고, 난점은 마지막 벡터를 discrete token으로 안정적으로 반올림해야 한다는 점입니다.

두 번째 길은 상태 공간 자체를 discrete하게 두는 것입니다. Multinomial Diffusion은 categorical transition을 사용했고 [S2], D3PM은 uniform replacement, embedding-neighbor transition, absorbing state를 하나의 transition-matrix 틀로 정리했습니다 [S3]. absorbing state가 `[MASK]`라면 forward process는 clean token을 점차 mask로 바꾸고, reverse model은 clean token posterior를 예측합니다.

$$
q(x_i^{(t)}=[MASK]\mid x_i^{(0)})=1-\alpha_t,
\qquad
q(x_i^{(t)}=x_i^{(0)}\mid x_i^{(0)})=\alpha_t
$$

**학습자:** 이 식만 보면 BERT의 random masking과 거의 같습니다.

**교수자:** 단일 training example은 닮을 수 있습니다. 하지만 diffusion LM은 noise level $t$, forward path, reverse likelihood 또는 그에 대응하는 objective, 반복 sampler를 함께 정의합니다. BERT를 한 번 호출해 mask를 채웠다고 diffusion generation이 되는 것은 아닙니다. DiffusionBERT는 바로 그 간극을 absorbing-state diffusion 관점에서 연결했습니다 [S5].

### Part 3. SEDD와 MDLM은 학습 목표를 다시 정리했다
**교수자:** discrete diffusion은 연속 공간의 score $\nabla_x\log p(x)$를 그대로 쓸 수 없습니다. SEDD는 discrete state 사이의 probability ratio를 추정하고 이를 위한 score entropy objective를 제안했습니다 [S6]. 이 계열은 mask 하나에만 의존하지 않는 continuous-time Markov chain diffusion을 가능하게 했습니다.

**학습자:** MDLM은 SEDD보다 더 복잡한 모델입니까?

**교수자:** 오히려 학습식을 단순하게 만든 것이 핵심입니다. absorbing-mask diffusion의 objective를 noise level에 따라 가중된 masked-language-model cross entropy로 정리하고, 현대적인 training recipe와 sampler를 결합했습니다 [S7]. 이 결과는 masked diffusion이 오래전 생각보다 AR perplexity에 가까이 갈 수 있음을 보였습니다.

| 계열 | 상태 | 대표 objective | 주된 강점 | 주된 난점 |
| --- | --- | --- | --- | --- |
| Continuous Diffusion-LM [S4] | word embedding | Gaussian denoising | gradient control | rounding과 embedding geometry |
| D3PM / masked diffusion [S3][S7] | categorical token, `[MASK]` | ELBO + CE 또는 weighted MLM | 단순한 corruption, infilling | 여러 mask의 조건부 의존 |
| SEDD [S6] | discrete CTMC state | score entropy | 일반 discrete transition | score validity와 sampler 복잡도 |
| Block diffusion [S11] | AR block + diffusion block | blockwise likelihood | variable length, cache 친화성 | block size와 양쪽 bias의 절충 |

### Part 4. LLaDA와 Dream은 diffusion을 LLM 규모로 올렸다
**교수자:** 2025년 LLaDA는 8B masked diffusion model을 from scratch로 pretrain하고 SFT까지 연결했습니다 [S8]. 핵심은 diffusion이 작은 text-generation 실험을 넘어 in-context learning과 instruction following을 갖는 대규모 LM이 될 수 있음을 보인 것입니다.

Dream 7B는 다른 길을 택했습니다. AR pretrained model을 초기값으로 사용하고 context-adaptive token-level noise rescheduling을 적용했습니다. arbitrary-order generation, infilling, quality-speed tradeoff를 전면에 내세웠습니다 [S9].

**학습자:** from-scratch diffusion과 AR-to-diffusion 전환 중 어느 쪽이 정답입니까?

**교수자:** 아직 정답이 아닙니다. from-scratch는 objective와 attention을 처음부터 일치시킬 수 있지만 학습비가 큽니다. AR 초기화는 이미 학습된 지식을 활용하지만 causal training에서 bidirectional denoising으로 넘어가는 mismatch를 다뤄야 합니다. Block Diffusion은 block 사이를 AR로 두고 block 안에서 diffusion을 수행해 variable length와 KV cache를 되찾으려는 절충입니다 [S11]. 2026년 연구는 이 설계 공간이 하나의 architecture로 수렴하지 않았음을 보여 줍니다 [S12].

#### 시각 자료 2. Diffusion LLM 계보
```mermaid
flowchart LR
    N["2015 diffusion 원리"] --> M["2021 multinomial / D3PM"]
    M --> C["2022 continuous Diffusion-LM"]
    M --> B["2022 DiffusionBERT"]
    M --> S["2023 SEDD"]
    B --> D["2024 MDLM"]
    D --> L["2025 LLaDA 8B"]
    D --> R["2025 Dream 7B"]
    D --> K["2025 Block Diffusion"]
    P["pretrained AR backbone"] --> F["2025 Fast-dLLM v2"]
    P --> A["2025 SDAR"]
    P --> X["2025 LLaDA2.0 16B/100B MoE"]
    P --> G["2026 DiffusionGemma 26B-A4B"]
    K --> F["2025 Fast-dLLM v2"]
    K --> A["2025 SDAR"]
    K --> X
    K --> G
    L --> I["2026 iLLaDA / LLaDA MoE v2"]
```

### Part 5. AR에서 block diffusion으로 전환하는 계보
**학습자:** Dream도 AR pretrained model에서 시작했다면, AR-to-diffusion 전환은 이미 설명한 것 아닌가요?

**교수자:** 초기화와 생성 계약의 전환을 구분해야 합니다. Dream은 AR 모델을 초기값으로 삼아 양방향 masked diffusion model로 적응시켰습니다 [S9]. 2025년 후반의 새 흐름은 여기에 `block` 경계를 명시합니다. 이미 학습된 AR의 장거리 문맥 처리와 지식을 최대한 유지하면서, block 내부만 병렬 denoising으로 바꾸려는 접근입니다. block 사이에는 여전히 왼쪽에서 오른쪽으로 진행하므로 완전 양방향 diffusion과 순수 AR의 중간 지점입니다.

Fast-dLLM v2는 pretrained AR model을 약 1B adaptation token으로 block dLLM에 맞추는 recipe를 제안했습니다. complementary attention mask로 AR objective를 유지하면서 block 안의 bidirectional context modeling을 함께 학습하고, block cache와 sub-block cache를 나눠 parallel decoding을 지원합니다 [S18]. 논문이 보고한 최대 2.5배 speedup은 해당 모델·hardware·decoding 설정의 결과이지, 전환 recipe만 적용하면 항상 얻는 상수는 아닙니다.

**학습자:** SDAR도 같은 방법입니까?

**교수자:** 목표는 비슷하지만 강조점이 다릅니다. SDAR는 AR pretraining의 compute efficiency를 출발점으로 삼고, 짧은 adaptation 뒤 block 사이를 autoregressive하게, block 안을 discrete diffusion으로 생성합니다. dense와 MoE scaling 실험을 통해 큰 모델일수록 block size와 decoding threshold 변화에 더 강인할 수 있다는 결과를 제시했습니다 [S19]. Fast-dLLM v2의 구체적인 complementary mask와 hierarchical cache를 SDAR 전체의 정의로 일반화해서는 안 됩니다.

LLaDA2.0은 이 전환을 frontier scale로 밀어 올렸습니다. AR model의 지식을 계승하면서 block size를 늘리고, full-sequence diffusion을 거쳐 다시 compact block으로 돌아오는 3단계 WSD adaptation을 사용해 16B와 100B MoE variant를 만들었습니다 [S20]. 이것은 `diffusion LM은 반드시 처음부터 다시 pretrain해야 한다`는 전제를 약화하지만, AR checkpoint만 바꾸면 공짜로 병렬 생성이 생긴다는 뜻은 아닙니다. attention contract, corruption objective, post-training, sampler를 다시 맞춰야 합니다.

**학습자:** DiffusionGemma도 이 전환 계보에 놓을 수 있습니까?

**교수자:** 넓게는 그렇습니다. DiffusionGemma는 Gemma 4의 26B-A4B MoE 기반을 사용하면서, prompt는 autoregressive encoder가 읽어 KV cache로 만들고 256-token canvas는 bidirectional decoder가 반복 denoising합니다. 완성된 canvas를 context에 붙인 뒤 다음 canvas로 넘어가는 multi-canvas block-autoregressive 구조입니다 [S21]. 따라서 `AR 계열 backbone 자산의 활용`, `block 내부 diffusion`, `block 사이 AR 진행`이라는 설계 축을 공유합니다. 다만 Fast-dLLM v2나 SDAR와 동일한 변환·학습 recipe라고 쓰면 안 됩니다.

| 전환 계열 | AR에서 가져오는 것 | block 안 생성 | 규모·특징 | 읽을 때 주의할 점 |
| --- | --- | --- | --- | --- |
| Fast-dLLM v2 [S18] | pretrained AR model과 AR objective | block diffusion + complementary mask | 약 1B-token adaptation, hierarchical cache | 보고 speedup은 실험 조건 의존 |
| SDAR [S19] | compute-efficient AR pretraining | discrete diffusion | dense/MoE scaling, 짧은 adaptation | 별도 paradigm의 공통 원리를 cache 구현과 혼동하지 않기 |
| LLaDA2.0 [S20] | AR knowledge와 MoE backbone | block/full-sequence/block의 단계적 적응 | 16B, 100B MoE | parameter scale과 active compute를 분리해 읽기 |
| DiffusionGemma [S21] | Gemma 4 기반 encoder와 cached prompt context | 256-token canvas의 uniform-state diffusion | 26B-A4B, encoder-decoder, multi-canvas | model-card 수치와 독립 비교 benchmark를 구분하기 |

이 계보의 의미는 AR과 diffusion이 서로 배타적인 진영이 아니라는 데 있습니다. 학습은 AR의 데이터·compute 효율을 활용하고, 생성은 block 내부 병렬 refinement를 사용하며, 긴 sequence는 block 사이 AR factorization으로 처리할 수 있습니다. 대신 block size가 커질수록 한 pass의 병렬성은 커지지만 token dependency와 재계산 부담도 커집니다. `어디까지 AR이고 어디부터 diffusion인가`가 새로운 모델 설계 변수가 된 것입니다.

### Part 6. Parallel decoding의 이득과 함정
**학습자:** 여러 위치를 같이 예측할 수 있다면 핵심 이득은 network forward 횟수 감소라고 보면 됩니까?

**교수자:** 맞지만 분모를 잊으면 안 됩니다. 단순한 latency 모델은 다음처럼 쓸 수 있습니다.

$$
T_{dLLM}\approx\sum_{t=1}^{T}\bigl(T_{forward}(L_t,B_t)+T_{select}(t)\bigr),
\qquad
\text{effective tokens/step}=\frac{\text{새로 확정된 token}}{\text{network evaluation}}
$$

$L_t$는 step에서 처리하는 token 폭, $B_t$는 batch입니다. 한 step에 여러 token을 확정해도 매번 긴 sequence를 양방향 attention으로 다시 읽으면 이득이 줄어듭니다. confidence threshold를 너무 낮추면 서로 의존하는 token을 동시에 잘못 확정합니다. 너무 높이면 한두 token만 확정해 AR과 비슷한 step 수를 씁니다 [S13].

sequence error가 중요한 reasoning에서는 요구 sampling step이 길이에 비례할 수 있다는 이론 결과도 있습니다 [S10]. 따라서 `parallelizable`과 `faster`를 같은 단어로 쓰면 안 됩니다.

### Part 7. 순서 자유도는 장점인 동시에 sampler 책임이다
**교수자:** 완전 양방향 diffusion LM은 왼쪽부터 확정할 필요가 없습니다. 중간 빈칸 채우기나 떨어진 위치의 동시 복원이 가능하고, 확정한 token의 수정을 허용하는 sampler에서는 rollback도 가능합니다. 표준 absorbing-mask reverse process에서 한 번 드러난 token은 다시 mask로 돌아가지 않으므로 rollback은 기본 계약이 아닙니다. 어느 위치를 먼저 확정할지와 확정 후 변경 가능 여부는 모델과 sampler가 결정해야 합니다. [S3][S7][S13]

**학습자:** confidence가 가장 높은 위치부터 채우면 자연스럽지 않습니까?

**교수자:** language modeling에는 `지금 높은 confidence`와 `전체 sequence에 좋은 commitment` 사이의 차이가 있습니다. 2026년 `Answer First, Reason Later`는 LLaDA와 Dream의 자유 순서 decoding이 수학 풀이가 채워지기 전에 최종 답 위치를 먼저 확정하고, reasoning을 축약하거나 붕괴시키는 현상을 보고했습니다 [S15]. frontier-gated commitment처럼 확정 가능한 위치 범위를 제한하면 reasoning과 병렬성 사이를 조절할 수 있습니다.

#### 시각 자료 3. Confidence만 보는 sampler의 실패
```mermaid
sequenceDiagram
    participant M as Masked response
    participant D as Denoiser
    participant S as Sampler
    D->>S: "정답 위치 confidence 0.98"
    S->>M: "마지막 답부터 확정"
    D->>S: "중간 reasoning은 아직 불확실"
    S->>M: "남은 칸을 이미 고정된 답에 맞춤"
    M-->>S: "answer-only 또는 왜곡된 reasoning"
```

### Part 8. 2026년 12월, 규모와 interface가 동시에 문제다
**교수자:** iLLaDA는 fully bidirectional masked diffusion을 12T token pretraining까지 확장했습니다 [S12]. LLaDA MoE v2는 30B-A3B 모델을 23.5T token으로 학습하며 MoE diffusion의 compute allocation과 expert scaling을 분석했습니다 [S14]. 다만 다른 AR 모델과의 benchmark는 동일 데이터·동일 compute 통제 실험이 아니므로 architecture 우열로 단정하지 않습니다.

**학습자:** 규모가 해결돼도 prompt를 받아 답하는 interface에는 문제가 남습니까?

**교수자:** 그렇습니다. native dLLM pretraining이 prompt와 continuation을 함께 무작위로 오염시키면, 실제 호출처럼 clean prompt에서 unknown suffix를 생성하는 조건과 어긋납니다. Prefix-Conditioned Diffusion은 prefix를 보존하고 AR supervision을, suffix에는 diffusion supervision을 적용합니다. 9월 개정판은 WSD 전환의 stable stage에서 이 방법을 평가하고 동일 decay stage 이후에도 이득이 남는 결과를 보고했습니다. clean prefix의 이득을 모든 dLLM 학습 설정에 그대로 적용할 수 있다고 해석하지는 않습니다. [S16]

마지막으로 score parameterization도 끝난 문제가 아닙니다. Mean-to-Score는 SEDD의 unconstrained score ratio가 어떤 clean-token posterior에서도 나올 수 없는 값이 될 수 있음을 분석하고, posterior mean에서 score로 가는 유효한 mapping을 제안했습니다 [S17]. 최신 연구가 많다는 사실은 성숙의 증거이면서, 아직 objective와 sampler의 표준형이 정해지지 않았다는 증거이기도 합니다.

**학습자:** 11월에 나온 연구에서는 block diffusion도 거의 왼쪽에서 오른쪽으로 생성한다고 하던데요. 결국 AR과 같다는 뜻인가요?

**교수자:** block 사이 순서와 block 안 token 확정 순서를 나눠야 합니다. Sarkar 등의 연구는 동일 크기 block을 순서대로 확정하면 block 내부를 무작위로 채워도 전체 위치와 확정 순서의 상관이 높아지는 점을 분석했습니다. 예를 들어 256개 위치를 64개씩 순차 block으로 나누면 내부가 무작위일 때도 기대 global Spearman 상관은 약 0.9375입니다. LLaDA-8B-Instruct의 두 schedule을 분석한 결과이며, 품질이나 추론 속도 비교는 수행하지 않았습니다. [S22]

**학습자:** 처음에 배운 continuous diffusion의 embedding 문제는 어떻게 발전했나요?

**교수자:** 11월 개정된 LDLM 연구는 미리 학습된 LM의 표현을 변환하는 encoder, latent denoiser, token decoder를 공동 학습합니다. 단순히 잘 복원되는 표현을 얻는 것만으로는 denoising에 적합한 latent가 되지 않아서 warmup, timestep sampling, decoder 입력 noise 등을 사용했습니다. OpenWebText와 LM1B 결과는 공동 표현 학습의 가능성을 보여 주지만 instruction-tuned 대규모 모델의 우위를 검증한 것은 아닙니다. [S23]

**학습자:** AR teacher의 다음-token 분포를 그대로 diffusion student에 가르치면 되지 않을까요?

**교수자:** Student는 오른쪽의 이미 드러난 token도 조건으로 쓰지만, AR teacher의 next-token 예측은 왼쪽 prefix만 조건으로 씁니다. 12월의 CrossDLM은 AR teacher의 sequence-level 확률을 이용해 관찰된 양쪽 문맥을 조건으로 삼고, 아직 모르는 token은 주변화하는 teacher target을 근사합니다. Student가 생성한 완성 후보를 이용해 모델당 약 0.10B rollout token으로 전환을 실험했습니다. 이 수치는 teacher scoring과 추가 학습 전체의 FLOPs가 아니라 생성한 rollout token 수입니다. [S24]

한편 Suppress-Release Decoding(SRD)은 학습을 바꾸지 않고 현재 확정된 prefix에서 멀리 떨어진 위치의 confidence를 초기에 낮추고 후반에는 완화합니다. LLaDA와 Dream의 open-ended generation에서 너무 이른 EOS 확정과 block 방식의 장황한 반복을 줄이는 결과를 보고했습니다. 이것은 길이 설정과 확정 정책이 만드는 오류의 사례이지 모든 diffusion 모델의 종료 문제를 해결한 것은 아닙니다. [S25]

## 자주 헷갈리는 포인트
- 모든 diffusion LLM이 `[MASK]`만 쓰는 것은 아니다. uniform-state, categorical CTMC, continuous embedding, deletion-insertion 계열도 있다.
- BERT의 MLM loss를 쓴다는 사실만으로 generative diffusion model이 되지 않는다.
- bidirectional attention은 prompt까지 매 step 동일하게 다시 계산해야 한다는 뜻일 수 있어, AR식 exact KV cache와 충돌한다.
- AR-to-block-diffusion conversion은 AR 지식을 보존하려는 계보이지, 학습 없이 attention과 sampler가 자동으로 바뀐다는 뜻이 아니다 [S18][S19][S20].
- arbitrary-order generation은 무조건 좋은 planning이 아니다. commitment policy가 reasoning 순서를 망칠 수 있다 [S15].
- 논문의 tokens/s는 sequence length, block size, 품질 허용치, hardware가 다르면 직접 비교할 수 없다.

## 핵심 정리
- diffusion LLM은 clean sequence를 오염시키는 forward process와 이를 되돌리는 learned reverse process로 text distribution을 모델링한다.
- 계보는 continuous embedding과 discrete token 두 갈래에서 출발해 SEDD, MDLM, LLaDA, Dream, block diffusion으로 확장됐고, 2025년 후반부터 AR 모델을 block diffusion으로 전환하는 흐름이 큰 축이 됐다.
- Fast-dLLM v2, SDAR, LLaDA2.0, DiffusionGemma는 AR의 학습 자산과 block 내부 병렬 denoising을 결합하지만 학습 recipe와 inference architecture는 서로 다르다 [S18][S19][S20][S21].
- parallel token update와 infilling은 가능한 강점이지만 rollback은 확정 token의 수정이 허용되는 sampler에서만 가능하다. 반복 full pass, conditional independence, commitment order가 비용과 품질을 좌우한다.
- 2026년 12월 현재 30B-A3B from-scratch MoE와 100B AR-adapted MoE 사례가 있으며, objective, clean-prefix interface, sampler와 표현 학습은 여전히 활발한 연구 대상이다 [S14][S16][S17][S20][S22][S23].

## 복습 체크리스트
- AR factorization과 diffusion reverse process를 각각 식으로 설명할 수 있는가?
- continuous Diffusion-LM, D3PM, SEDD, MDLM의 상태와 objective 차이를 말할 수 있는가?
- LLaDA와 Dream의 pretraining 출발점 차이를 설명할 수 있는가?
- Fast-dLLM v2, SDAR, LLaDA2.0, DiffusionGemma가 AR과 diffusion을 결합하는 방식을 비교할 수 있는가?
- parallel decoding이 느려질 수 있는 두 가지 이유를 말할 수 있는가?
- commitment order가 reasoning 품질을 바꾸는 이유를 설명할 수 있는가?

## 참고 이미지
![LLaDA의 forward masking과 reverse generation](https://ml-gsai.github.io/LLaDA-demo/static/images/method.svg)

- [I1] LLaDA 원 저자 프로젝트의 method diagram이다. clean text를 mask로 오염시키는 forward process, masked sequence에서 여러 token을 복원하는 reverse process, prompt를 고정한 conditional generation을 한 그림에서 비교하므로 Part 1, Part 2, Part 4의 연결에 사용한다.

## 출처
| 번호 | 제목 | 발행 주체 | 날짜 | URL | 사용 이유 |
| --- | --- | --- | --- | --- | --- |
| [S1] | Attention Is All You Need | Vaswani et al. | 2017-06-12 | [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762) | causal Transformer와 AR 비교 기준 |
| [S2] | Argmax Flows and Multinomial Diffusion | Hoogeboom et al. | 2021-02-10 | [https://arxiv.org/abs/2102.05379](https://arxiv.org/abs/2102.05379) | categorical diffusion의 초기 계보 |
| [S3] | Structured Denoising Diffusion Models in Discrete State-Spaces | Austin et al. | 2021-07-07 | [https://arxiv.org/abs/2107.03006](https://arxiv.org/abs/2107.03006) | D3PM과 absorbing-mask transition |
| [S4] | Diffusion-LM Improves Controllable Text Generation | Li et al. | 2022-05-27 | [https://arxiv.org/abs/2205.14217](https://arxiv.org/abs/2205.14217) | continuous word-vector diffusion |
| [S5] | DiffusionBERT | He et al. | 2022-11-28 | [https://arxiv.org/abs/2211.15029](https://arxiv.org/abs/2211.15029) | BERT와 absorbing diffusion의 연결 |
| [S6] | Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution | Lou et al. | 2023-10-25 | [https://arxiv.org/abs/2310.16834](https://arxiv.org/abs/2310.16834) | SEDD와 score entropy |
| [S7] | Simple and Effective Masked Diffusion Language Models | Sahoo et al. | 2024-06-11 | [https://arxiv.org/abs/2406.07524](https://arxiv.org/abs/2406.07524) | MDLM objective와 sampler |
| [S8] | Large Language Diffusion Models | Nie et al. | 2025-02-14 | [https://arxiv.org/abs/2502.09992](https://arxiv.org/abs/2502.09992) | LLaDA 8B pretraining과 SFT |
| [S9] | Dream 7B: Diffusion Large Language Models | Ye et al. | 2025-08-21 | [https://arxiv.org/abs/2508.15487](https://arxiv.org/abs/2508.15487) | AR 초기화와 arbitrary-order generation |
| [S10] | Theoretical Benefit and Limitation of Diffusion Language Model | Feng et al. | 2025-02-13 | [https://arxiv.org/abs/2502.09622](https://arxiv.org/abs/2502.09622) | sequence correctness와 sampling-step 한계 |
| [S11] | Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models | Arriola et al. | 2025-03-12 | [https://arxiv.org/abs/2503.09573](https://arxiv.org/abs/2503.09573) | AR block과 diffusion block의 결합 |
| [S12] | Improved Large Language Diffusion Models | Nie et al. | 2026-06-24 | [https://arxiv.org/abs/2606.25331](https://arxiv.org/abs/2606.25331) | iLLaDA 12T-token scaling |
| [S13] | Fast-dLLM: Training-free Acceleration of Diffusion LLM | Wu et al. | 2025-05-28 | [https://arxiv.org/abs/2505.22618](https://arxiv.org/abs/2505.22618) | confidence-aware parallel decoding의 dependency 문제 |
| [S14] | LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models | Zhu et al. | 2026-08-04 | [https://arxiv.org/abs/2608.03457](https://arxiv.org/abs/2608.03457) | 30B-A3B MoE diffusion scaling |
| [S15] | Answer First, Reason Later: Commitment Order in Diffusion LLMs | Yeom et al. | 2026-08-06 | [https://arxiv.org/abs/2608.05687](https://arxiv.org/abs/2608.05687) | arbitrary-order commitment의 reasoning 실패 |
| [S16] | Reducing Pretraining-Generation Mismatch in Diffusion Language Models | Lu et al. | 2026-08-10, v2 2026-09-26 | [https://arxiv.org/abs/2608.09424v2](https://arxiv.org/abs/2608.09424v2) | clean-prefix prompt continuation mismatch와 후속 decay 대조 실험 |
| [S17] | Mean-to-Score Discrete Diffusion | Li et al. | 2026-07-23 | [https://arxiv.org/abs/2607.21372](https://arxiv.org/abs/2607.21372) | discrete score의 posterior compatibility |
| [S18] | Fast-dLLM v2: Efficient Block-Diffusion LLM | Wu et al. | 2025-09-30 | [https://arxiv.org/abs/2509.26328](https://arxiv.org/abs/2509.26328) | 약 1B token으로 AR model을 block dLLM으로 적응하는 recipe와 hierarchical cache |
| [S19] | SDAR: A Synergistic Diffusion-AutoRegression Paradigm for Scalable Sequence Generation | Cheng et al. | 2025-10-07 | [https://arxiv.org/abs/2510.06303](https://arxiv.org/abs/2510.06303) | AR pretraining과 block 내부 discrete diffusion을 결합한 전환 계보 |
| [S20] | LLaDA2.0: Scaling Up Diffusion Language Models to 100B | Bie et al. | 2025-12-10 | [https://arxiv.org/abs/2512.15745](https://arxiv.org/abs/2512.15745) | 3단계 AR-to-dLLM adaptation과 16B/100B MoE scaling |
| [S21] | DiffusionGemma Model Card | Google DeepMind | 2026-06-10 | [https://gemma.ai/models/diffusiongemma/model-card/](https://gemma.ai/models/diffusiongemma/model-card/) | Gemma 4 기반 encoder-decoder와 256-token multi-canvas diffusion의 공식 사양 |
| [S22] | Schedule-Calibrated Commitment Order in Blockwise Masked Diffusion Language Models | Sarkar et al. | 2026-11-11 | [https://arxiv.org/abs/2611.15234](https://arxiv.org/abs/2611.15234) | block schedule에 따른 commitment order 측정 보정 |
| [S23] | How to Train Your Latent Diffusion Language Model Jointly With the Latent Space | Meshchaninov et al. | 2026-05-08, v2 2026-11-08 | [https://arxiv.org/abs/2605.07933v2](https://arxiv.org/abs/2605.07933v2) | continuous latent와 denoiser의 공동 학습 |
| [S24] | Distilling Language Knowledge Across Generative Processes | Zhang et al. | 2026-12-02 | [https://arxiv.org/abs/2612.03006](https://arxiv.org/abs/2612.03006) | CrossDLM의 양방향 관찰 조건에 맞춘 AR teacher supervision |
| [S25] | Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models | Fan et al. | 2026-12-10 | [https://arxiv.org/abs/2612.16437](https://arxiv.org/abs/2612.16437) | 길이 설정과 EOS commitment에 따른 품질 저하 |
