---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## 4. Neuron의 현재 기준선은 2.34 vLLM V1 plugin이다

**학습자:** Neuron도 `vllm serve`를 쓰니 vLLM의 AWS device option 정도로 보면 됩니까?

**교수자:** control plane은 익숙하지만 backend 계약은 다릅니다. Neuron 2.31에서 소개된 `vllm-neuron` plugin은 Trn2와 Trn3를 대상으로 vLLM serving stack을 연결합니다. 공식 문서는 continuous batching, prefix caching, EAGLE3 speculative decoding, structured output, disaggregated inference를 설명합니다. [S3][S4]

**학습자:** 이전 NxD Inference 기반 예제도 계속 같은 경로입니까?

**교수자:** 아닙니다. AWS는 새 plugin이 NxD Inference에 의존하지 않는다고 설명하고 migration guide를 따로 둡니다. 2.34.0은 vLLM 0.32.0과 plugin 0.32.0.1.3.0을 제공하며 multi-LoRA, CPU KV offload, llm-d KV-aware routing을 추가했습니다. 12월 17일의 2.34.1은 plugin 0.32.0.1.4.0으로 Trn3 Gen2의 Arm host를 지원하기 시작했지만 collective 제약이 남습니다. [S6][S7] production 문서에는 `Neuron SDK + vllm-neuron + vLLM + instance generation`을 한 세트로 기록해야 합니다. [S3][S4][S6]

## 5. V0 종료는 단순한 이름 변경이 아니다

**학습자:** 기존 V0 container가 잘 돌면 그대로 유지해도 되지 않습니까?

**교수자:** AWS는 2026년 2월 26일 공지에서 Neuron 2.28부터 vLLM V0와 V0 기반 Neuron container를 지원하지 않는다고 명시했습니다. 현재 문서를 따라가려면 V1 plugin으로 migration 계획을 세워야 합니다. [S5]

**학습자:** migration에서 API만 같으면 되는 것 아닌가요?

**교수자:** scheduler와 cache, speculative decoding 방식, topology 설정이 바뀔 수 있습니다. 예를 들어 vLLM Neuron 문서는 continuous batching과 prefix caching을 기본 활성화하고, speculative decoding은 EAGLE3 범위를 명시합니다. disaggregated inference는 NIXL/LIBFABRIC과 EFA를 통한 KV transfer를 사용합니다. 기존 flag를 복사하는 대신 feature별 migration table로 검증해야 합니다. [S3][S4]

## 기준일 당시 연구 및 구현 확인 항목

- Neuron 2.34의 vLLM V1 plugin과 이전 NxD Inference/V0 경로를 구분할 수 있다. [S3][S4][S5]
