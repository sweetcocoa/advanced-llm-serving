---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## 먼저 보는 지원 상태 지도

| 분류 | 2026-12-18 상태 | 포함 항목 | 이 강의에서 쓰는 의미 |
| --- | --- | --- | --- |
| 릴리스된 엔진 지원 | 공식 모델 목록과 mainline 실행 경로가 존재 | vLLM DiffusionGemma 및 Nemotron Labs Diffusion [S1][S4][S24], SGLang LLaDA2.x [S20][S21], LMDeploy SDAR [S22] | 엔진마다 지원 모델과 최적화 범위가 다르므로 `dLLM 지원` 한 칸으로 합치지 않음 |
| 제한된 엔진 실행 | 공개 모델 카드가 vLLM 실행법을 제공하지만 모델 고유 기능 일부가 빠짐 | Ouro fixed-depth vLLM inference, adaptive exit 미지원 [S5][S6] | 모델을 serve할 수는 있으나 연구 모델의 계산 적응성을 온전히 보존하지 못함 |
| 공개 연구 구현 | 저자 repository에서 설치·실험·benchmark 가능 | Fast-dLLM, dKV-Cache, Sparse-dLLM, dInfer, Sangam, Archer [S7][S8][S9][S10][S11][S13][S14] | 재현과 통합의 출발점이며 범용 production SLA를 보장하는 release는 아님 |
| 논문 구현/제안 | 논문에서 end-to-end 평가됐지만 일반 엔진 release로 확인되지 않음 | Ouro/Huginn continuous depth batching [S16] | 설계와 측정 결과는 있으나 운영 채택 전 자체 통합·검증이 필요 |
| text dLLM 공식 지원 미확인 | 공식 supported-model 표에 text diffusion LM이 없음 | TensorRT-LLM [S23] | image/video diffusion beta를 text dLLM 지원으로 읽지 않음 |

여기서 vLLM의 공통 diffusion 설정과 metric은 `지원 가능한 생성 형태`가 엔진 contract로 승격됐다는 증거다 [S18][S19]. 그러나 지원 모델 표에 없는 checkpoint까지 자동으로 실행된다는 뜻은 아니다. 모델별 backbone, attention mode, sampler와 state 구현은 여전히 별도로 확인해야 한다 [S1][S3].

**교수자:** 이 표에서 가장 중요한 열은 모델 이름이 아니라 상태입니다. GitHub repository가 있다고 해서 admission control, cancellation, streaming, observability, multi-tenant isolation까지 갖춘 serving engine이 되는 것은 아닙니다.

**학습자:** 그러면 `실행 가능`과 `서비스 가능` 사이에 별도의 검증 단계가 필요하겠네요.

**교수자:** 맞습니다. 앞으로 각 기술을 볼 때 `어떤 계산을 줄였는가`, `어떤 근사를 넣었는가`, `누가 batch를 관리하는가`, `실패와 취소를 어떻게 처리하는가`를 따로 묻겠습니다.

## 장면 2. DiffusionGemma는 vLLM의 첫 native dLLM 지원이다

**교수자:** vLLM 팀과 Google DeepMind 팀은 DiffusionGemma를 vLLM이 native로 지원하는 첫 diffusion LLM이라고 명시합니다. 공식 recipe도 offline inference 예제를 제공합니다. 이것은 별도 연구 script가 vLLM을 일부 호출하는 것과 다릅니다. [S1][S4]

**학습자:** scheduler를 diffusion 전용으로 새로 만든 겁니까?

**교수자:** 핵심은 기존 speculative decoding data path를 재사용한 것입니다. 한 denoising step의 canvas를 여러 draft token처럼 보고, accept 또는 renoise 결과를 기존 경로에 연결합니다. vLLM 설명에 따르면 scheduler, model runner, Gemma4 backbone은 대부분 재사용하고 diffusion-specific `ModelState`와 sampler를 둡니다. sampling 결과가 0 token일 수 있도록 한 변경도 `ModelState`가 제어합니다. [S1]

**학습자:** 왜 Model Runner V2가 중요합니까?

**교수자:** MRV2는 persistent per-request state와 이번 step의 input tensor를 분리합니다. active request에는 수명 동안 고정 row를 배정하고, 실제 실행 순서에 맞춰 GPU에서 input을 gather합니다. `ModelState`는 모델이 custom input preparation과 request-specific state를 정의할 수 있게 합니다. AR token counter만으로 표현하기 어려운 canvas, denoising step, self-conditioning state를 core scheduler 전체에 흩뿌리지 않고 모델 경계에 둘 수 있습니다. [S1][S2][S3]

DiffusionGemma의 model state는 backbone을 두 모드로 운용합니다. encoder mode는 causal attention으로 prompt KV를 쓰고, decoder mode는 bidirectional attention으로 encoder KV를 읽되 쓰지 않습니다. sampler는 per-request GPU buffer를 미리 할당하고 hot path의 GPU-to-CPU sync 없이 batched accept/renoise를 수행하도록 구현돼 있습니다. [S3]

**학습자:** 그렇다면 8월의 `DiffusionConfig` 추가는 DiffusionGemma 전용 코드와 무엇이 다릅니까?

**교수자:** `DiffusionConfig`는 모델 이름이 아니라 canvas 길이와 최대 denoising iteration이라는 공통 scheduling 값을 표현합니다. vLLM은 이 canvas를 speculative-decoding data path의 draft token과 scheduled token 의미를 빌려 처리합니다 [S18]. 온라인 benchmark 쪽에도 diffusion decoding metric을 가져오는 경로가 생겼으므로 AR의 tokens/s만 보지 않고 denoising 동작을 별도로 관측할 수 있습니다 [S19]. 다만 이 두 기반 기능이 새로운 dLLM의 `ModelState`와 sampler 구현을 대신하지는 않습니다. 현재 `DiffusionConfig.model_options`는 모델별 schema로 검증되므로 Nemotron의 selection policy를 다른 sampler에 그대로 넣을 수 없습니다. [S18]

**학습자:** diffusion canvas를 결정 문제에도 쓸 수 있나요?

**교수자:** vLLM 0.35.0의 structured reads 예제는 고정 텍스트를 `diffusion_seed_canvas`와 `diffusion_pinned`로 지정하고, 선택지 위치만 denoise한 뒤 `diffusion_read_only`로 해당 위치의 logprobs를 얻습니다. 이는 일반 AR JSON grammar의 token별 제약과 다른 모델별 실행 계약입니다. 예제는 causal prefill과 bidirectional denoising이 한 batch에 섞이므로 FlashInfer 강제 지정이 거부된다고 명시합니다. [S28]

**학습자:** 그러면 AR과 성능 특성도 같다고 봐도 됩니까?

**교수자:** 아닙니다. native support는 execution path의 통합을 뜻하지, AR의 exact cache economics를 상속한다는 뜻이 아닙니다. DiffusionGemma는 fixed-length canvas를 여러 step 정제하며 entropy budget과 convergence rule을 사용합니다. output length, denoising step 상한, batch 크기가 함께 latency와 메모리를 결정합니다. [S1]

## 장면 3. 엔진 이름보다 모델과 실행 기능을 함께 확인한다

**학습자:** 이제 네 엔진 모두 diffusion을 지원한다고 요약해도 됩니까?

**교수자:** 그렇게 쓰면 가장 중요한 차이가 사라집니다. 2026년 12월 18일의 공식 자료를 기준으로 상태는 다음과 같습니다.

| 엔진 | 확인된 text dLLM 범위 | runtime 기능을 읽는 법 | 현재 판단 |
| --- | --- | --- | --- |
| vLLM | DiffusionGemma 및 Nemotron Labs Diffusion [S1][S4][S24] | 공통 설정과 모델별 구현을 구분; Nemotron은 AR mode도 선택 가능 [S18][S24] | 공식 native 지원 |
| SGLang | LLaDA2.x, SDAR, DiffusionGemma 등 [S20][S21] | LLM runtime dispatch, cache correctness, overlap scheduling, graph, 모델별 알고리즘을 구분 | 모델별 release와 기능 조합 검증 필요 |
| LMDeploy | SDAR [S22] | 지원 목록뿐 아니라 `dllm_block_length`, denoising step, unmasking strategy 설정을 함께 확인 | 공식 목록에 포함된 text dLLM 경로 |
| TensorRT-LLM | 공식 표에서 text dLLM 미확인 [S23] | visual generation의 diffusion beta는 image/video 모델 경로 | text dLLM 지원으로 분류하지 않음 |

**학습자:** Nemotron Labs Diffusion은 같은 checkpoint로 AR과 diffusion을 비교할 수 있나요?

**교수자:** vLLM 공식 모델 표에서는 기본 masked block diffusion의 canvas 길이와 confidence threshold 등을 `--diffusion-config`에서 조정하고, `--hf-overrides '{"ar_mode": true}'`로 AR 경로를 선택할 수 있다고 설명합니다. 같은 checkpoint라도 생성 정책과 품질이 달라질 수 있으므로 두 모드의 품질, step 수, stable-final latency를 함께 비교해야 합니다. [S24]

**학습자:** SGLang에 roadmap이 있으면 아직 실행되지 않는다는 뜻 아닙니까?

**교수자:** roadmap 제목만 보고 판단하면 안 됩니다. 새 roadmap은 LLaDA2.2 block routing, insertion/deletion decoding 및 Ascend 경로, SDAR 등을 추적하고 release note에는 DiffusionGemma도 등장합니다. streaming, cancellation, cache correctness와 Dream, Nemotron Labs Diffusion 등의 항목은 계획과 실제 release를 구분해서 봐야 합니다. [S20][S21]

**학습자:** LMDeploy는 지원 목록에 SDAR 한 줄만 있으면 충분합니까?

**교수자:** 최소한 실제 설정 표면도 확인해야 합니다. LMDeploy는 block length, denoising step, confidence threshold와 unmasking strategy를 엔진 설정으로 노출합니다. 이는 text dLLM semantics를 runtime이 알고 있다는 근거입니다. 그렇다고 다른 diffusion checkpoint까지 자동 호환된다는 뜻은 아닙니다. [S22]

**교수자:** 마지막으로 부재의 증거는 조심해서 씁니다. TensorRT-LLM에 text dLLM이 `절대 없다`고 단정하지 않고, `2026-12-18 공식 supported-model 표에서 확인하지 못했다`고 기록합니다. 같은 표에 있는 diffusion beta는 FLUX, Wan, LTX 같은 image/video generation 모델을 가리킵니다. 지원표가 바뀌면 이 판정도 다시 확인해야 합니다. [S23]

## 장면 4. Ouro의 vLLM 지원은 모델을 돌리지만 adaptive exit를 보존하지 않는다

**교수자:** Ouro는 같은 block을 반복하며 token별 learned exit distribution으로 계산 깊이를 조절하는 LoopLM입니다. 저자들은 1.4B와 2.6B 모델을 공개했고, 7.7T token pretraining과 latent iterative computation을 보고했습니다. [S6]

**학습자:** 공개 model card에 vLLM server 명령이 있으니 production support로 분류하면 되지 않습니까?

**교수자:** model card의 주의 문구를 함께 읽어야 합니다. vLLM 실행법은 제공하지만, vLLM은 현재 inference optimization 특성상 adaptive exit를 지원하지 않는다고 명시합니다. 따라서 vLLM 경로는 고정된 loop depth로 모델을 실행하는 호환 경로입니다. Ouro의 핵심인 easy token의 조기 종료를 serving throughput으로 전환하지 못합니다. [S5]

**학습자:** 출력 품질이 틀린다는 뜻입니까?

**교수자:** 그 의미는 아닙니다. 정해진 full depth로 계산하면 모델은 실행됩니다. 제한은 `요청이나 token 난이도에 따라 compute를 줄이는 기능`입니다. 이 차이는 운영 비용에서 큽니다. 평균 loop 수가 최대 loop 수보다 작아도 batch가 늘 full depth를 돈다면 이론적인 adaptive compute 절감이 wall-clock 절감으로 이어지지 않습니다.

**학습자:** Huginn은 어떻습니까?

**교수자:** Huginn 공식 repository는 fast inference through vLLM 지원을 밝히고, 논문은 최소 vLLM 구현과 KV-cache sharing을 설명합니다. 그러나 일반 vLLM scheduler가 token을 forward pass 중간의 loop에서 빼고 다른 token으로 채우는 depth scheduler를 제공한다는 뜻은 아닙니다. [S15][S17]

## 장면 보강. 12월 연구는 scheduler의 실행 경계도 바꾼다

**학습자:** online scheduler가 출력 토큰 수나 denoising step 수를 예측하면 충분합니까?

**교수자:** block마다 필요한 step 수와 각 step의 실제 비용이 다릅니다. Denoising Surface 논문은 block 위치와 내부 step이라는 두 축으로 workload를 표현하고, prompt 기반 predictor로 실행 비용을 추정해 shortest-job-first scheduling에 사용합니다. 저자 조건에서 latency 개선을 보고했지만 범용 엔진의 기본 scheduler라는 뜻은 아닙니다. 운영에서는 block별 step 분포와 실행 비용, 긴 요청의 대기 시간까지 확인해야 합니다. [S25]

**학습자:** 매 denoising step마다 host scheduler가 개입해야 할까요?

**교수자:** 12월 14일 공개된 ChronoServe는 block 전환을 GPU 내부로 옮깁니다. 미리 확보한 KV page와 GPU state table을 이용해 여러 step을 이어 실행하고, prompt와 denoising block을 공통 CUDA graph로 batch합니다. 논문은 여섯 모델에서 LMDeploy/vLLM 대비 peak throughput 개선을 보고하지만, 배포 전에는 cancellation 응답 시간과 page 반환, graph 밖 상태의 정합성을 별도로 검증해야 합니다. [S26]

**학습자:** 전역 bidirectional 모델의 refresh/reuse 간섭은요?

**교수자:** dLLMSlice는 refresh를 layer 단위로 나눠 완료된 layer를 재계산하지 않고 SM을 refresh와 reuse 사이에 재할당합니다. 저자 실험은 LLaDA-8B/Dream-7B에서 SLO별 capacity 개선을 보였지만 장문 요약에서는 tail latency가 늘기도 했습니다. 이는 approximate KV 자체를 exact하게 만든 것이 아니라 scheduling이 추가 근사를 도입하지 않은 사례입니다. 두 12월 논문 모두 연구 근거로 분류하고 범용 엔진 릴리스로 간주하지 않습니다. [S27]

## 기준일 당시 연구 및 구현 확인 항목

- DiffusionGemma와 Nemotron Labs Diffusion의 vLLM native 지원과 Ouro의 제한된 vLLM 실행을 구분할 수 있다. [S1][S4][S5][S24]
- Model Runner V2의 `ModelState`가 비표준 생성 상태를 엔진 안에 넣는 방식을 설명할 수 있다. [S2][S3]
- vLLM의 `DiffusionConfig`와 diffusion metric이 모델별 통합을 대신하는 것이 아니라 공통 runtime contract를 제공한다는 점을 설명할 수 있다. [S18][S19]
- vLLM, SGLang, LMDeploy, TensorRT-LLM의 text dLLM 지원 범위와 성숙도를 공식 자료에 근거해 구분할 수 있다. [S20][S21][S22][S23]
- Fast-dLLM, dKV-Cache, Sparse-dLLM이 각각 무엇을 재사용하고 무엇을 근사하는지 구분할 수 있다. [S7][S8][S9][S10]
- dInfer가 dLLM inference를 어떤 구성 요소로 나누는지 설명하고, vLLM native support와 동일시하지 않을 수 있다. [S11][S12]
- Sangam의 반복 prefill/decode와 deficit token-budget scheduling을 설명할 수 있다. [S13]
- Archer가 rollback을 보존하기 위해 prompt와 response의 cache 경계를 다르게 잡는 이유를 설명할 수 있다. [S14]
- Ouro/Huginn에서 token continuous batching과 continuous depth batching이 다른 이유를 설명할 수 있다. [S15][S16][S17]
