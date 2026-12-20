---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: 레이어별 KV 예산과 저장 precision

기존 $2 L H_{kv} d_{head} N_{tok} b$ 는 K와 V의 크기가 같고 모든 레이어가 full attention인 모델의 논리적 저장량 예시다. 실제 allocation에서는 page 끝의 남는 slot, rank 간 KV 복제, dtype 및 scale, cache reuse와 layer 유형까지 세어야 한다.

vLLM은 full attention과 sliding-window attention을 함께 갖는 모델에서 각 레이어 유형에 맞게 서로 다른 수의 page를 할당한다. [S5] 단순 가정으로 16개 full-attention layer와 16개 4096-token window layer가 있고 입력이 32768 tokens라면, 전부 full attention으로 계산한 경우와 비교한 논리적 KV token-layer 수는 $(16\cdot32768+16\cdot4096)/(32\cdot32768)=56.25\%$다. 실제 physical bytes에는 group padding·block overhead가 추가된다.

2026년 12월 vLLM의 FP8 KV 문서는 tensor-scale 및 일부 backend의 head-scale 방식을 설명하고, dense MLA/HW 조합에 한해 NVFP4 저장 경로도 다룬다. [S6] Weight quantization과 KV quantization은 다른 선택이며, KV 정확도와 backend 조건을 따로 검증한다. TensorRT-LLM은 block reuse와 host/disk tier의 제한을 별도 문서화한다. [S3]
