---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## 3. Ascend는 compatibility row 하나를 통째로 고른다

**교수자:** vLLM Ascend 설치 문서는 `vllm-ascend`, vLLM, PyTorch, `torch-npu`, CANN을 하나의 compatibility set으로 취급하라고 명시합니다. main branch를 쓸 때도 임의 vLLM tag가 아니라 검증된 commit을 따르라고 안내합니다. [S2]

**학습자:** package resolver가 설치에 성공하면 호환되는 것 아닌가요?

**교수자:** Python dependency가 맞는 것과 custom op, driver, firmware, graph capture가 실제 hardware에서 맞는 것은 다릅니다. model support 표도 feature를 TP, EP, PD disaggregation, piecewise/full ACL graph처럼 분리합니다. 모델 이름 옆에 체크 하나가 있다고 모든 조합이 된다고 읽으면 안 됩니다. [S2][S4]

**교수자:** production manifest에는 최소한 다음을 함께 기록합니다.

```text
hardware + firmware/driver + CANN + torch/torch-npu
+ vLLM + vllm-ascend + model revision + precision
+ TP/EP/DP topology + graph mode + collective settings
```

## 6. AFD는 Attention과 FFN을 별도 서비스로 만든다

**학습자:** AFD는 prefill/decode disaggregation과 같은 겁니까?

**교수자:** 분리 축이 다릅니다. prefill/decode 분리는 sequence phase를 나누고, Attention-FFN Disaggregation은 같은 Transformer layer의 stateful attention 경로와 routed expert compute를 나눕니다. vLLM AFD plugin은 vLLM request lifecycle을 유지하면서 두 역할을 독립 rank group으로 배치합니다. [S5][S6]

```mermaid
sequenceDiagram
    participant A as Attention ranks
    participant X as AFD connector
    participant F as FFN ranks
    A->>X: attention activations
    X->>F: dispatch
    F->>X: expert outputs
    X->>A: combine result
    Note over A,F: scaling freedom과 두 번의 통신 경계를 함께 얻는다
```

**교수자:** Ascend synchronous decode 경로는 `CAMP2pAFDConnector`가 CAMP2P/HCCL custom op를 쓰고 `FULL_DECODE_ONLY` ACL graph를 지원합니다. asynchronous `CAMAsyncAFDConnector`는 Attention과 FFN을 겹치지만 graph 지원과 feature 조합이 다릅니다. connector 이름 하나가 모든 stage와 graph mode를 지원한다고 보면 안 됩니다. [S5][S6]

## 7. AFD의 benchmark를 production claim으로 확대하지 않는다

**학습자:** 공식 blog에 throughput과 TTFT 개선 수치가 있으니 바로 capacity planning에 써도 됩니까?

**교수자:** 아닙니다. 발표는 plugin을 experimental로 분류하고, 일부 실험은 forced expert balancing, 축소 layer, 제한된 hardware 조건을 사용했다고 명시합니다. repository도 exact vLLM version, model runner, graph, ubatch와 hardware-gated test의 제한을 기록합니다. [S5][S6]

**교수자:** 도입 단계는 다음처럼 나눕니다.

1. 지원 model, connector, stage와 graph mode를 공식 matrix에서 확인한다.
2. exact version set으로 correctness baseline을 만든다.
3. natural routing을 사용하는 production trace로 EP baseline과 AFD를 비교한다.
4. p50/p99, collective time, graph hit, quality와 failure recovery를 측정한다.
5. plugin upgrade를 독립된 rollout으로 취급한다.

## 기준일 당시 연구 및 구현 확인 항목

- vLLM AFD의 Attention-FFN 분리, CAMP2P/HCCL connector, ACL graph 범위와 experimental 상태를 설명할 수 있다. [S5][S6]
