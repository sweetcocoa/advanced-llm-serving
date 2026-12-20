---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: vLLM PCP와 DCP 배포 및 검증

2026-12-19 공개된 Context Parallelism Architecture 문서와 12월 현재 deployment guide를 함께 확인했다. [S5][S10]

### PCP: 긴 prompt의 query 계산을 분산한다

vLLM에 구현된 PCP는 Model Runner V2에서 global prompt의 query token들을 여러 rank로 분배한다. Dense causal attention에서 뒤쪽 query가 더 많은 과거 위치를 읽어 부하가 치우치므로, 길이가 같은 chunk를 가정하면 앞·뒤 chunk를 쌍으로 배정하는 방식이 유리하다. 예를 들어 2개 rank에서 4개 chunk (C0,C1,C2,C3)가 있다면 rank 0에는 C0·C3, rank 1에는 C1·C2를 배정한다. 각 query는 원래 token 위치와 causal mask를 유지한다. [S10]

일반적인 ring attention은 rank 사이 KV block을 순차 교환하며 partial attention을 누적할 수 있다. [S11] 12월 vLLM의 PCP는 MLA의 작은 latent KV를 이용해 새로 계산한 KV를 gather하고 query는 각 rank에서 계산하는 경로를 구현한다. DCP=1이면 PCP rank마다 자기 TP head slice에 해당하는 전체 KV cache를 유지한다. 즉 PCP로 prompt 계산이 분산되어도 KV capacity가 반드시 같은 배율로 늘지는 않는다. [S10]

### DCP: KV의 중복 저장과 decode 읽기를 줄인다

호환되는 DCP는 각 요청의 cached token들을 기존 rank에 나누고, 각 rank에서 local shard의 attention을 계산하여 partial output과 softmax 정규화 정보를 합친다. GQA에서 `TP=8`, KV head 4개라면 head당 2개 rank의 중복을 제거하기 위해 `DCP=2`를 검토할 수 있다. MLA처럼 공유 latent KV가 1개인 모델에서는 호환 조건에 맞으면 `DCP=TP`도 가능하다. [S5][S10]

실행 시 `--decode-context-parallel-size`는 새 GPU를 추가하지 않는다. `--prefill-context-parallel-size`는 GPU 수를 곱하는 축이다. 현재 양쪽을 함께 켜는 것은 compatible sparse MLA 등 특정 모델·backend 조합으로 제한되며, dense MLA와 GQA의 PCP/DCP 기능은 구분해서 확인한다. Hybrid layer도 모두 같은 방식으로 shard되는 것은 아니다. [S5]

### 예시: 8 GPU 한 노드에서 DCP 비교

공식 배포 가이드에는 MLA 레시피 중 하나로 DeepSeek-R1의 TP=8, DCP=8이 제시된다. 다음은 해당 비교를 시작할 수 있는 설정 예시다. 설치한 모델, attention backend, GPU와 dtype을 가이드에서 확인하고 먼저 `DCP=1` baseline을 측정한다. [S5]

```bash
vllm serve deepseek-ai/DeepSeek-R1 --tensor-parallel-size 8 --decode-context-parallel-size 8
```

같은 model version과 최대 context에서 출력 일치·정확도 허용오차, startup log의 GPU KV cache size, maximum concurrency, TTFT, TPOT p95를 기록한다. DCP에서 긴 문맥 읽기가 분산되어도 매 decode step의 query/output collective 비용이 있기 때문에 짧은 요청에서는 오히려 TPOT이 늘 수 있다. PCP 비교는 전체 GPU budget을 맞춰 기존 DP/TP 구성을 재배치하고 측정한다. [S5][S10]

기존 sparse attention 실습도 유지하되 최신 vLLM에서는 일부 SM100 sparse indexer decode logits buffer 크기를 `VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB` 등으로 제어할 수 있다. 이 temporary buffer 비용은 KV 상주 용량과 다른 항이다. [S12] Ascend의 PCP/DCP 제품 지원은 CANN, 모델 및 KPool indexer의 구체적 조건을 별도 가이드에서 확인해야 한다. [S13]
