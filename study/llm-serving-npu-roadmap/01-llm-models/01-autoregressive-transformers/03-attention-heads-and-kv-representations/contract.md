---
id: "attention-heads-and-kv-representations"
---

# 학습 계약

## 학습 범위

Query와 KV head 그룹 구성 및 KV 표현 방식이 attention 수학, 요청당 논리적 캐시 크기와 실행 비용에 미치는 영향을 다룬다.

## 학습 목표

- 배치, 시퀀스 길이, head 개수, head 차원으로 Q·K·V의 모양을 적고, prefill과 decode에서 각각 어떤 축이 달라지는지 추적한다.
- MHA·MQA·GQA의 head 배정과 KV cache 크기를 직접 계산하고, head를 공유해도 query마다 읽은 결과가 달라지는 이유를 설명한다.
- MLA에서 latent와 위치용 key를 캐시하는 이유를 projection 이동과 RoPE의 위치 의존성으로 설명한다.
- 체크포인트의 논리적 캐시 크기와 런타임에서 관찰한 메모리·지연을 구분해 해석한다.
