---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: 토큰 prefix, cache isolation과 라우팅

현재 vLLM의 prefix hash는 토큰 block과 앞 block의 hash, 필요한 경우 이미지 식별자 등의 추가 정보를 조합한다. 같은 문자열처럼 보이더라도 chat template 또는 tokenizer·이미지 입력이 달라지면 안전한 재사용 여부가 달라질 수 있다. 선택적인 `cache_salt`도 첫 block hash에 들어가며, 같은 salt를 쓰는 요청 사이에서만 cache reuse가 이루어진다. [S7]

입력이 4096 tokens이고 앞 3072 tokens의 KV를 재사용할 수 있다면 새로 계산해야 하는 것은 나머지 1024 tokens다. suffix의 prefill 및 생성은 여전히 필요하고, 남은 query는 보존된 prefix의 KV를 읽는다. 따라서 75% 토큰 hit가 정확히 75% TTFT 감소를 의미하지 않는다. vLLM의 `request_prefill_kv_computed_tokens`와 queue/TTFT 지표를 함께 확인한다. [S8]

여러 worker에서는 cache가 있는 곳으로 보내는 것이 중요하지만 해당 worker가 혼잡하면 load가 낮은 worker에서 재계산하는 편이 유리할 수 있다. Dynamo의 KV routing과 TensorRT-LLM의 KV cache system은 이 문제를 각각 worker selection과 cache storage 계층에서 설명한다. [S9][S3]
