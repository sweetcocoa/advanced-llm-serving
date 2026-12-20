---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## Part 3. Cloud에서 2026년 주류에 가까운 것은 병목 분리가 보이는 기술이다

**교수자:** cloud 쪽에서 2026년 주류에 가장 가까운 신호는 `prefill과 decode를 다른 문제로 본다`는 점입니다. vLLM이 disaggregated prefill을 별도 기능으로 다루는 것은, 긴 문맥 서비스에서 prefill이 독립 병목으로 취급된다는 뜻입니다. 다만 12월 공식 문서에도 experimental 표시가 남아 있으므로 구조의 채택 신호와 특정 connector/engine의 배포 성숙도를 구별해야 합니다 [S1].

**학습자:** 어떤 상황에서 그게 진짜 채택 신호가 되나요?

**교수자:** 이런 체크가 가능할 때입니다.

| cloud 체크포인트 | 채택 신호 | 실험 신호 |
| --- | --- | --- |
| 요청 분포 | 긴 prompt, 짧은 응답이 반복적으로 관측된다 [S1] | 짧은 요청이 대부분인데 긴 문맥 서비스라고 막연히 가정한다 |
| 병목 위치 | TTFT와 prefill 비중이 실제로 크다 [S1] | decode 문제인지도 모른 채 구조만 복잡하게 만든다 |
| 운영 경계 | prefill/decode 분리 후 모니터링 포인트를 팀이 이해한다 | 구조만 분리하고 tail latency 원인을 추적하지 못한다 |

**교수자:** 반대로 speculative decoding은 강력하지만 `선별 도입`입니다. decode 병목이 크고, draft/verify 경로를 운영할 준비가 된 팀에선 분명 매력적입니다 [S2]. 하지만 acceptance가 낮거나 응답이 짧으면 기대 이득이 흐려집니다.

**학습자:** structured outputs가 붙은 서비스에서 prefill, decode, validation 중 무엇을 먼저 계측해야 합니까?

**교수자:** 먼저 응답 계약을 적습니다. 그다음에 `어떤 schema 제약을 decode 중 적용할지`, `업무 규칙 검증이 무엇인지`, `미완료·업무 규칙 실패 때만 repair를 로컬/ cloud 어디서 할지`를 봅니다. 긴 prompt와 짧은 구조화 응답 서비스라면, structured outputs가 있어도 먼저 prefill 병목을 해결해야 할 가능성이 큽니다 [S1]. 반대로 응답이 길거나 제약 decode 비용이 크면 decode 최적화와 예외 경로 설계가 같이 올라옵니다 [S2][S13].

**교수자:** 실패 사례 하나를 보죠. 계약서 심사 API가 모든 응답을 JSON Schema로 강제한다고 합시다. 팀이 speculative decoding을 먼저 붙였는데, 실제론 prompt가 길고 업무 규칙 검증에서 자주 재시도가 일어나 p95가 더 나빠졌습니다. 이건 기능이 틀린 게 아니라, 병목과 예외 경로를 반대로 읽은 겁니다.

## Part 4. On-Device는 "NPU 지원"보다 채택 신호 체크리스트가 중요하다

**학습자:** on-device 쪽은 01, 02 챕터에서도 비슷한 문서들이 나왔습니다. 이번 챕터는 무엇이 달라야 하나요?

**교수자:** 이번 챕터는 벤더 이름을 더 적는 대신, `2026년에 어떤 신호가 보여야 도입을 밀어도 되는가`를 봅니다. 제공된 공식 자료를 묶어 읽으면 최소한 세 가지는 분명합니다. provider나 runtime surface가 공식화돼 있고 [S3][S4], hybrid workflow가 문서 언어로 올라왔으며 [S5], NPU target이 독립 실행 대상으로 다뤄집니다 [S6]. 여기까지는 채택 신호예요. 하지만 그 다음 줄을 채워야 실제 제품이 됩니다.

| on-device 체크포인트 | 2026 채택 신호 | 아직 실험으로 남는 신호 |
| --- | --- | --- |
| 실행 surface | provider/runtime 경로가 공식 문서로 정리돼 있다 [S3][S4][S6] | 데모 스크립트만 있고 운영 surface가 불분명하다 |
| fallback 가시성 | 어떤 연산이 NPU에 남고 어디서 되돌아오는지 계측 가능하다 [S3][S6] | "NPU 사용"만 보이고 CPU/GPU fallback 비율을 모른다 |
| hybrid 정책 | local 처리와 cloud 보강의 경계가 workflow로 설명된다 [S5] | 실패 시 무조건 cloud로 던져 버려 privacy 경계가 흔들린다 |
| 제품 계약 | 제약 decode, 업무 검증, 예외 복구가 장치 경로와 충돌하지 않게 설계돼 있다 | structured outputs를 붙인 뒤 업무 검증과 예외 복구가 전부 CPU나 cloud로 새어 나간다 |
| 배포 현실성 | 지원 장치군과 운영체제 범위가 분명하다 [S4][S6] | 한 SKU 데모 성공을 범용 호환성으로 착각한다 |

**학습자:** 마지막 두 줄이 특히 03 챕터답네요. 이전 챕터보다 훨씬 제품 냄새가 납니다.

**교수자:** 바로 그 차이가 중요합니다. 2026년에 on-device가 성숙했다는 말은 `모든 것을 NPU에 올릴 수 있다`가 아닙니다. `실패를 어디서, 어떻게 흡수할지 설계 언어가 생겼다`는 뜻에 더 가깝습니다.

**교수자:** 실패 사례도 보겠습니다. 회의 요약 앱이 on-device 데모에서는 잘 돌아갔는데, 실제 배포 뒤에는 특정 모델에서 schema가 지원되지 않거나 응답이 max token에서 중단되고, 업무 규칙 검증도 자주 실패했다고 합시다. 앱은 예외 복구를 위해 cloud를 부르기 시작했고, 그 순간 privacy 약속과 latency 예산이 동시에 흔들렸습니다. 이건 NPU가 느려서가 아닙니다. structured outputs 요구를 제품 계약으로 설계하지 않고, 추론 경로 뒤에 덧붙였기 때문입니다.

## Part 5. 2026년 분류표를 명확히 적어 보자

**학습자:** 이제 표로 딱 정리해 주세요. 무엇이 주류 진입이고, 무엇이 선별 도입이고, 무엇이 비분류입니까?

**교수자:** 아래 표는 이번 수업의 최종 판정입니다. 구조화 출력 row는 의도적으로 `비분류`로 둡니다.

| 항목 | 상태 | 왜 그렇게 보나 | 먼저 확인할 운영 질문 |
| --- | --- | --- | --- |
| Disaggregated serving | 주류 진입 | prefill/decode 분리가 공식 기능 수준으로 다뤄지고, 긴 문맥 workload의 병목이 명확하다 [S1] | 우리 서비스의 TTFT와 prefill 비중이 정말 큰가? |
| Speculative decoding | 선별 도입 | decode 병목에서 강력하지만, draft/verify 경로와 acceptance 편차를 함께 감당해야 한다 [S2] | 응답 길이와 acceptance가 이 기능의 비용을 상쇄하는가? |
| Provider 기반 NPU offload | 주류 진입 | provider/runtime/NPU target이 공식 surface로 정리돼 있어 반복 가능한 진입 경로가 보인다 [S3][S4][S6] | 실제 operator coverage와 fallback 비율은 얼마인가? |
| Hybrid execution | 주류 진입 | workflow 차원에서 local 처리와 cloud 보강 경계가 문서 언어로 올라왔다 [S4][S5][S6] | cloud escalation 조건이 privacy 정책과 충돌하지 않는가? |
| Structured outputs | 비분류인 제품 요구 신호 | JSON Schema·grammar 제약은 serving 기능으로 직접 문서화되어 있다 [S13]. 다만 하드웨어 maturity는 별도 판정하지 않는다. 형식 오류는 constrained decoding으로 줄이고, 업무 규칙 검증과 미완료 시 예외 경로가 cloud/hybrid 선택 압력을 높인다고 본다. | schema 제약 비용·업무 규칙 검증·미완료 복구를 각각 어떻게 계측하는가? |
| 단일 경로의 범용 NPU 이식성 | 아직 실험 | 제공된 자료가 모두 runtime, provider, workflow, target별 경계를 전제로 한다 [S3][S4][S5][S6] | 장치군이 넓어졌을 때 검증 비용이 감당 가능한가? |

## Part 5-1. 2026년 상반기 보강: serving 키워드는 더 시스템 쪽으로 이동했다

**학습자:** 3월 기준 표에서 최신 자료를 더 보면 무엇이 바뀌나요?

**교수자:** 방향이 더 또렷해졌습니다. 2026년 상반기 키워드는 `더 빠른 서버 엔진`보다 `더 큰 시스템에서 상태를 어떻게 옮기고 배치할 것인가`에 가깝습니다. vLLM의 disaggregated prefilling 문서는 prefill/decode 사이 KV cache transfer를 connector 문제로 드러내고 [S7], NIXL은 point-to-point data transfer와 RDMA/GPU-Direct 계열 backend를 독립 레이어로 설명합니다 [S8]. NVIDIA Dynamo 1.0 자료는 disaggregated serving과 wide expert parallel을 GB200 NVL72 같은 rack-scale 환경에서 함께 언급합니다 [S9]. NVL72 하드웨어 문서는 72 GPU L1 domain과 NVLink switch tray를 구체적으로 드러내며 [S10], GB300 NVL72 페이지는 liquid cooling, attention 성능, per-MW throughput을 reasoning inference 맥락에 둡니다 [S11]. 마지막으로 topology-aware scheduling 자료는 rack-scale fabric을 flat GPU pool로 보면 안 된다는 운영 메시지를 줍니다 [S12].

| 2026 H1 키워드 | 상태 | 왜 중요한가 | 먼저 볼 운영 질문 |
| --- | --- | --- | --- |
| KV transfer / NIXL | 주류 진입 후보 | disaggregated serving이 KV cache 이동을 핵심 경로로 만들었다 [S7][S8] | prefill과 decode 사이 전송 p95를 계측하는가? |
| Rack-scale topology | 주류 진입 후보 | NVLink domain, rack partition, scheduler abstraction이 SLO와 직접 연결된다 [S10][S12] | GPU count가 아니라 fabric locality를 보고 배치하는가? |
| Wide expert parallel / MoE serving | 선별 도입 | MoE는 compute 절감과 all-to-all 통신 비용을 동시에 만든다 [S9] | expert routing이 rack boundary를 넘는가? |
| Facility-aware throughput | 주류 운영 지표 후보 | liquid cooling, per-MW throughput, power/cooling headroom이 serving capacity로 올라왔다 [S11] | TPS뿐 아니라 TPS/MW와 throttling 신호를 보는가? |
| Structured outputs / tool calling surface | 제품 요구 신호 | serving API 표면에서 JSON Schema·grammar 제약과 모드별 schema-constrained tool calling을 제공한다 [S13][S14]. 병목은 제약 decode, 업무 검증, 예외 복구로 나누어 관측해야 한다. | 제약 decode·업무 검증·미완료 복구 비용을 어떻게 재는가? |

**학습자:** 결론은 2026년 상반기에는 "LLM serving을 잘한다"가 점점 "상태 이동과 배치를 잘한다"로 바뀌는군요.

**교수자:** 바로 그겁니다. kernel, scheduler, network, rack, power가 한 문장 안에서 같이 움직이기 시작했습니다.

## Part 5-2. 2026년 7월 업데이트: serving control plane을 별도 층으로 보자

**학습자:** KV transfer와 topology-aware scheduling을 각각 도입하면 되는 것 아닌가요? 왜 control plane을 따로 봐야 하나요?

**교수자:** 엔진 하나만 운영할 때는 그럴 수 있다. 하지만 prefill worker, decode worker, KV cache, 여러 backend가 함께 움직이면 "어느 요청을 어느 worker에 보낼지"가 독립된 시스템 문제가 된다. NVIDIA Dynamo의 현재 feature matrix는 SGLang, TensorRT-LLM, vLLM을 대상으로 disaggregated serving, KV-aware routing, SLA-based planner, request migration 등의 지원 여부를 한 표에서 드러낸다 [S15].

| control-plane 기능 | 학습할 핵심 질문 | 주의할 점 |
| --- | --- | --- |
| KV-aware routing | 이미 계산한 prefix/KV가 있는 worker로 보낼 수 있는가? | cache hit만 보고 queueing·전송 p95를 놓치면 안 된다 |
| SLA-based planner | latency 목표와 부하를 함께 보고 배치하는가? | 평균 TPS가 좋아도 tail latency가 나빠질 수 있다 |
| request migration | 요청을 다른 worker로 옮길 수 있는가? | backend별 지원 상태와 KV 이동 비용이 다르다 |
| backend feature matrix | 같은 API가 모든 backend에서 같은 보장을 하는가? | 지원 표시를 성능·운영 성숙도의 동의어로 보면 안 된다 |

**교수자:** 여기서 중요한 것은 Dynamo를 무조건 채택하라는 뜻이 아니다. control plane이라는 학습 단위를 별도로 두자는 뜻이다. serving 엔진의 kernel 최적화와 routing 정책을 분리하면, "왜 cache hit인데도 p95가 높지?", "왜 같은 OpenAI 호환 API가 backend마다 다른가?" 같은 운영 질문을 더 정확히 다룰 수 있다 [S15].

## Part 5-3. 2026년 하반기: 생성 방식과 backend의 변경을 구분한다

**학습자:** native dLLM 지원, NPU GA, 새로운 attention backend는 모두 주류 진입 신호인가요?

**교수자:** 범위를 따로 적어야 합니다. vLLM의 공식 모델 표는 DiffusionGemma와 Nemotron Labs Diffusion을 포함합니다. 후자는 동일 checkpoint의 AR mode도 제공하지만 sampler와 품질 조건을 고정하지 않으면 serving 비교가 아닙니다. [S16] attention backend는 장치, KV dtype과 mask에 따라 다르고 MLA의 prefill/decode 선택도 분리됩니다. [S17]

| 하반기 변화 | 채택 판단 | 먼저 확인할 것 |
| --- | --- | --- |
| vLLM text dLLM [S16] | 모델별 엔진 통합 신호 | step·commit·cancel·stable-final latency, 품질 |
| attention backend 선택 [S17] | 기능 조합별 채택 후보 | 실제 kernel, KV layout, mask, p99 |
| TensorRT-LLM PyTorch-only [S18] | legacy engine 배포의 migration 요구 | checkpoint 직접 로드, 지원 feature, graph 및 throughput 회귀 |
| vLLM Neuron GA [S19] | Trn2/Trn3의 공식 채택 신호 | native PyTorch, compiler artifact, 모델·하드웨어별 기능 조합 |

**교수자:** GA는 모든 모델과 기능 조합의 SLA 보장이 아니며, dLLM 모델 목록도 모든 반복 생성 정책의 범용 지원을 의미하지 않습니다. 위의 변화는 도입 후보를 넓히되, 동일 trace와 품질에서 각각 검증하도록 만드는 신호입니다.

## 기준일 당시 연구 및 구현 확인 항목

- 2026년 기술을 `채택 신호`, `실험 신호`, `비분류 요구 신호`로 구분할 수 있다.
- 2026년 상반기에 새로 강해진 `KV transfer`, `NIXL/RDMA`, `rack-scale topology`, `wide expert parallel`, `power/cooling headroom` 키워드를 serving 관점으로 설명할 수 있다.
- `structured outputs`를 인프라 기술이 아니라 제품 요구 신호로 봐야 하는 이유와, 현재 소스 범위에서는 왜 `비분류`로 두는지 설명할 수 있다.
- Dynamo 같은 control plane에서 backend별 feature matrix를 확인하고, routing·planning 기능을 지원 여부와 운영 성숙도로 구분할 수 있다.
