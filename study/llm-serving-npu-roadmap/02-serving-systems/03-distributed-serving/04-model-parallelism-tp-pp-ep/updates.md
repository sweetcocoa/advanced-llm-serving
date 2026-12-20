---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: Context Parallelism을 병렬화 표에 추가한다

TP/PP/EP에 이어 CP는 한 시퀀스의 token 위치 축을 나눈다. 전통적인 Megatron CP에서는 token별로 독립적인 연산을 rank-local로 수행하고, attention에 필요한 원격 KV는 통신으로 얻는다. 학습에서 TP의 normalization/dropout activation을 나누는 sequence parallelism과 CP를 구분해야 한다. [S3]

vLLM은 prefill context parallelism(PCP)과 decode context parallelism(DCP)을 구분한다. PCP는 prompt query의 일부를 각 rank에 배정해 TTFT를 줄일 수 있고, DCP는 기존 KV 중복 rank 사이에 cached token을 나눠 decode의 메모리 수용량과 읽기 대역폭을 개선할 수 있다. 2026-12-20 확인한 deployment guide의 기본 GPU 수는 `DP × PP × PCP × TP`이며 DCP는 이 중 이미 할당된 rank를 재사용한다. [S4][S5]

예를 들어 GQA에서 KV head 4개, TP=8이면 head당 2개 rank에 KV가 중복될 수 있다. 호환 모델에서 DCP=2는 그 두 rank에 token을 나눠 중복을 줄인다. DCP는 임의의 GPU 추가를 의미하지 않으며, TP와 KV head 및 backend 조건을 확인해야 한다. PCP 단독은 KV cache 사본을 유지할 수 있어 decode 용량을 같은 비율로 늘리지 않는다. 자세한 attention merge 및 배포 실습은 [Long-Context Serving and KV Memory](../../02-cache-batching-and-generation/06-long-context-serving-and-kv-memory/README.md#context-parallelism-pcp와-dcp)로 이어진다. [S4]

PP도 최근 vLLM tuning 문서에서 stage별 layer 수를 지정하거나 긴 prefill chunk를 stage에 공급해 bubble을 줄이는 경로를 설명한다. 균일 stage 시간과 작은 요청들만을 가정한 bubble 근사식을 실제 요청 스케줄링 정책에 그대로 넣기보다 전체 stage idle·통신·TTFT를 계측한다. [S1]
